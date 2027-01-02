#pragma once

#include "../option.h"
#include "mipx/mip_solver.h"

namespace mipx::cli {

struct TreeOptions : OptionGroup {
    TreeOptions() : OptionGroup("Tree search (MIP)") {}

    /// Not given, the solve takes MipSolver::defaultSearchProfile().
    Option<SearchProfile> search_profile{
        *this,
        {"--search-stable, --search-default, --search-aggressive",
         "How far the search leans on strong branching, estimates and restarts",
         "default on one thread, else aggressive"},
        BySpelling<SearchProfile>{
            {SearchProfile::Stable, SearchProfile::Default, SearchProfile::Aggressive}},
        kUnset};
    Option<NodePolicy> serial_node_policy{
        *this,
        {"--serial-node-policy", "Order of the serial tree's queue", "the search profile's"},
        choice<NodePolicy>({{"best-first", NodePolicy::BestFirst},
                            {"best-estimate", NodePolicy::BestEstimate},
                            {"depth-biased", NodePolicy::DepthBiased},
                            {"hybrid-estimate", NodePolicy::HybridEstimate}},
                           {"Invalid serial node policy: {value}", 2}),
        kUnset,
        &MipSolver::setSerialNodePolicyOverride};
    Option<Int> best_bound_interval{
        *this,
        {"--best-bound-interval",
         "Take a best-bound node at least once in N picks. 0 is off. Serial tree"},
        lenientInteger("N"),
        &MipSolver::getBestBoundInterval,
        &MipSolver::setBestBoundInterval};
    Option<Int> plunge_depth{*this,
                             {"--plunge-depth",
                              "Nodes to dive after a branching, once there is an incumbent or with "
                              "--no-incumbent-dive. 0 is off. Serial tree"},
                             lenientInteger("N"),
                             &MipSolver::getPlungeMaxDepth,
                             [](MipSolver& solver, Int depth) {
                                 solver.setPlungeControls(depth, solver.getPlungeBoundQuotient());
                             }};
    Action no_plunge{*this, {"--no-plunge", "--plunge-depth 0"}, [this] { plunge_depth.set(0); }};
    Option<Real> plunge_bound_quotient{
        *this,
        {"--plunge-bound-quotient",
         "Do not dive into a node whose bound is this far behind the best, relatively"},
        lenientNumber("Q"),
        &MipSolver::getPlungeBoundQuotient,
        [](MipSolver& solver, Real quotient) {
            solver.setPlungeControls(solver.getPlungeMaxDepth(), quotient);
        }};
    Option<Real> plunge_gap_quotient{
        *this,
        {"--plunge-gap-quotient",
         "Measure that as a share of the gap instead, once there is an incumbent",
         defaultsOf<MipSolver>().getPlungeGapQuotient()
             ? showValue(*defaultsOf<MipSolver>().getPlungeGapQuotient())
             : "off"},
        lenientNumber("Q"),
        kUnset,
        &MipSolver::setPlungeGapQuotient};
    Option<Int> incumbent_dive{
        *this,
        {"--incumbent-dive",
         "Until there is an incumbent, dive for about this many nodes at a time. Serial tree"},
        lenientInteger("NODES"),
        &MipSolver::getIncumbentDive,
        &MipSolver::setIncumbentDive};
    Action no_incumbent_dive{
        *this, {"--no-incumbent-dive", "--incumbent-dive 0"}, [this] { incumbent_dive.set(0); }};
    Option<bool> compact_node_queue{*this,
                                    {"--compact-node-queue", "A node queue that takes less memory"},
                                    false,
                                    &MipSolver::setCompactNodeQueue};
    Option<bool> inherit_bounds{
        *this,
        {"--[no-]inherit-bounds", "Start a node from the bounds its parent tightened"},
        &MipSolver::getInheritBoundsEnabled,
        &MipSolver::setInheritBoundsEnabled};
    Option<bool> lp_objective_cutoff{
        *this,
        {"--[no-]lp-objective-cutoff",
         "Stop a node's LP once its bound is no better than the incumbent"},
        true,
        &MipSolver::setLpObjectiveCutoffEnabled};
    Option<bool> objective_integrality{
        *this,
        {"--[no-]objective-integrality",
         "Where the objective's values form a grid, prune at the next of them and round the "
         "final bound to the grid"},
        &MipSolver::getObjectiveIntegralityEnabled,
        &MipSolver::setObjectiveIntegralityEnabled};
    Option<bool> objective_propagation{
        *this,
        {"--[no-]objective-propagation", "Propagate the incumbent's cutoff as a row"},
        &MipSolver::getObjectivePropagationEnabled,
        &MipSolver::setObjectivePropagationEnabled};
    Option<bool> pre_lp_propagation{
        *this,
        {"--[no-]pre-lp-propagation", "Propagate rows to prune nodes before their LP"},
        false,
        &MipSolver::setPreLpPropagationEnabled};
    Option<bool> pre_lp_propagation_bounds{
        *this,
        {"--[no-]pre-lp-propagation-bounds",
         "Keep the bounds of integer columns that propagating rows before a node's LP finds"},
        false,
        &MipSolver::setPreLpPropagationBoundsEnabled};
    Option<bool> implied_integer_bounds{
        *this,
        {"--[no-]implied-integer-bounds",
         "Round the bounds of a continuous column if an equation makes it whole"},
        &MipSolver::getImpliedIntegerBounds,
        &MipSolver::setImpliedIntegerBounds};
    Option<bool> implied_integer_branching{
        *this,
        {"--[no-]implied-integer-branching",
         "Branch also on a continuous column if an equation makes it whole"},
        &MipSolver::getImpliedIntegerBranching,
        &MipSolver::setImpliedIntegerBranching};
    Option<bool> tree_presolve_enabled{
        *this,
        {"--[no-]tree-presolve", "Presolve at some tree nodes of models with integer columns only"},
        true,
        &MipSolver::setTreePresolveEnabled};
    Option<bool> tree_presolve_auto{
        *this,
        {"--[no-]tree-presolve-auto", "Set its controls from the model"},
        true,
        &MipSolver::setTreePresolveAutoTuning};
    Option<Int> tree_presolve_max_depth{*this,
                                        {"--tree-presolve-max-depth", "Deepest node it runs at"},
                                        lenientInteger("N", 1),
                                        24};
    Option<Int> tree_presolve_min_frac{
        *this,
        {"--tree-presolve-min-frac",
         "Run it also at a node with this many fractional columns. No effect on small binary "
         "models with --tree-presolve-auto"},
        lenientInteger("N", 1),
        8};
    /// Takes the two above to the solver as well, which sets the three at once.
    Option<Int> tree_presolve_depth_frequency{
        *this,
        {"--tree-presolve-depth-frequency", "Run it at every Nth depth"},
        lenientInteger("N", 1),
        3,
        [this](MipSolver& solver, Int frequency) {
            solver.setTreePresolveControls(*tree_presolve_max_depth, *tree_presolve_min_frac,
                                           frequency);
        }};
    Option<bool> no_symmetry{
        *this,
        {"--no-symmetry", "Turn symmetry handling off. It is on by default", ""},
        false,
        [](MipSolver& solver, bool off) { solver.setSymmetryEnabled(!off); }};
    Option<bool> symmetry_detect{
        *this,
        {"--symmetry-detect",
         "Detect general symmetry on the presolved model and print what it finds. The solve "
         "does not use it; its time counts against --time-limit"},
        &MipSolver::getSymmetryDetectionReport,
        &MipSolver::setSymmetryDetectionReport};
    Option<bool> orbital_fixing{
        *this,
        {"--[no-]orbital-fixing",
         "Detect general symmetry on the presolved model and use it in the tree: at each node, "
         "fix the columns that symmetry maps onto a column branched to its lower bound. When "
         "on, it replaces the symmetry handling that --no-symmetry turns off, and runs with or "
         "without --no-symmetry. No effect with both --portfolio-arms and --parallel-conflicts"},
        &MipSolver::getOrbitalFixing,
        &MipSolver::setOrbitalFixing};
    Option<bool> auto_orbital_fixing{
        *this,
        {"--[no-]auto-orbital-fixing",
         "Use orbital fixing where the symmetry handling that --no-symmetry turns off has added "
         "no symmetry cut by the start of the root LP, and general symmetry beyond full "
         "orbitopes is found. Decided once, before the tree starts, and never in a sub-MIP. No "
         "effect with --no-symmetry, or with both --portfolio-arms and --parallel-conflicts"},
        &MipSolver::getAutoOrbitalFixing,
        &MipSolver::setAutoOrbitalFixing};
    Option<bool> orbitopal_fixing{
        *this,
        {"--[no-]orbitopal-fixing",
         "Detect full orbitopes on the presolved model and use them in the tree: at each node, "
         "fix what keeps each orbitope's columns sorted on the rows branched on. With "
         "--orbital-fixing, that handles the rest of the symmetry. Like it, it replaces the "
         "symmetry handling that --no-symmetry turns off, and has no effect with both "
         "--portfolio-arms and --parallel-conflicts"},
        &MipSolver::getOrbitopalFixing,
        &MipSolver::setOrbitopalFixing};
    Option<bool> symmetry_fixing{
        *this,
        {"--[no-]symmetry-fixing",
         "Detect general symmetry on the presolved model and fix columns by it before the "
         "root LP: of columns that symmetry maps onto each other, the first is one or all "
         "are zero. Runs with or without the symmetry handling above"},
        &MipSolver::getSymmetryFixing,
        &MipSolver::setSymmetryFixing};
};

}  // namespace mipx::cli
