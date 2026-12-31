#include "help.h"

#include "mipx/barrier.h"
#include "mipx/dual_simplex.h"
#include "mipx/heuristic_runtime.h"
#include "mipx/mip_solver.h"
#include "mipx/presolve.h"
#include "options.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <utility>

namespace mipx::cli {

namespace {

std::string onOff(bool on) {
    return on ? "on" : "off";
}

std::string number(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "%.10g", value);
    return buffer;
}

/// `lp`'s setting, and `mip`'s where it is another.
std::string lpAndMip(bool lp, bool mip) {
    return lp == mip ? onOff(lp) : onOff(lp) + ", " + onOff(mip) + " for a MIP";
}

/// The name at `value`'s place in its enum.
template <typename Enum, std::size_t N>
std::string nameOf(Enum value, const char* const (&names)[N]) {
    const auto at = static_cast<std::size_t>(value);
    return at < N ? names[at] : "?";
}

/// What each rule of kPresolveRuleFlags does, in that order.
constexpr std::pair<std::string_view, const char*> kPresolveRuleTexts[] = {
    {"forcing-rows", "Fix the columns of a row that only one point satisfies"},
    {"dual-fixing", "Fix a column at the bound its cost and every row allow"},
    {"coeff-tightening", "Tighten the coefficients of integer columns in inequalities"},
    {"integer-row-strengthening", "Round and strengthen inequalities over integer columns (MIP)"},
    {"aggregator", "Substitute implied-free columns out of equations, with fill-in"},
    {"free-col-substitution", "Substitute implied-free singleton columns out of their row"},
    {"zero-cost-singletons", "Turn a zero-cost singleton column into its row's slack"},
    {"dominated-columns", "Fix columns by bounds on the row duals (LP)"},
    {"dependent-equations", "Drop equations that others imply (LP)"},
    {"dual-implied-equations",
     "Make a two-entry row an equation when an optimum has it tight (LP)"},
    {"implied-equations", "Make a row an equation when its activity allows no slack"},
    {"proven-implied-equations",
     "Limit --presolve-implied-equations to rows proven tight with outward rounding"},
    {"column-gap-implied-equations",
     "Limit --presolve-implied-equations to rows whose gap is small in each column's units"},
    {"parallel-cols", "Merge or fix parallel continuous columns"},
    {"parallel-row-intersection",
     "Merge parallel rows into one on the intersection of their "
     "sides"},
    {"equation-probing", "Probe the binary columns of a single equation (MIP)"},
    {"continuous-equation-probing",
     "The same, only where the equation's other columns are continuous (MIP)"},
    {"parity-fixing", "Fix and substitute integer columns by equations modulo 2 (MIP)"},
    {"pairwise-dominated-columns", "Fix a column that another one dominates"},
    {"covering-dominated-columns",
     "The same, only where most rows are set covering or partitioning (MIP)"},
    {"late-rounds", "Go on past the round limit while rounds still reduce enough (MIP)"},
    {"doubleton-fill-in", "Let a two-entry equation's substitution add entries to rows"},
    {"doubleton-cancellation", "Let a two-entry equation's substitution cancel entries"},
    {"aggregator-cancellation", "Let the aggregator's substitutions cancel entries"},
    {"aggregator-long-pass",
     "Try more of the aggregator's substitutions, kept if they halve the entries"},
    {"sparsify", "Add multiples of equations to rows where that cancels entries"},
    {"size-gate", "Hold the costly rules back until the cheap ones stop reducing"},
    {"skip-bound-only-rounds", "Start no new round for tightened bounds alone (LP)"},
    {"extended-dual-fixing", "Dual fixing where the bounds make the locking rows redundant"},
    {"single-equation-dual-fixing", "Dual fixing where one equation is the only lock"},
    {"dual-fixing-substitution",
     "Replace a column locked by one row with a binary column, x = u + (l - u) z (MIP)"},
    {"dual-fixing-complement",
     "The same where the binary column relaxes the row, x = l + (u - l) z (MIP)"},
    {"enumeration", "Propagate every assignment of short binary rows (MIP)"},
    {"enumeration-clique-merging",
     "Merge cliques and drop the rows they dominate, with "
     "--presolve-enumeration (MIP)"},
    {"probing", "Probe binary columns at 0 and at 1 (MIP)"},
};

static_assert(std::size(kPresolveRuleTexts) == kNumPresolveRuleFlags);
static_assert([] {
    for (std::size_t r = 0; r < kNumPresolveRuleFlags; ++r) {
        if (kPresolveRuleTexts[r].first != kPresolveRuleFlags[r].flag) {
            return false;
        }
    }
    return true;
}());

/// The kPresolveRuleFlags rules whose setting in `options` differs from an LP's
/// default under the dual simplex, each as "<flag> on|off", comma-separated;
/// "none" when none does.
std::string presolveDifferences(const PresolveOptions& options) {
    const PresolveOptions dual_defaults = PresolveOptions::dualSimplex();
    std::string out;
    for (const auto& rule : kPresolveRuleFlags) {
        if (options.*rule.option != dual_defaults.*rule.option) {
            if (!out.empty()) {
                out += ", ";
            }
            out += std::string(rule.flag) + (options.*rule.option ? " on" : " off");
        }
    }
    return out.empty() ? "none" : out;
}

HelpGroup presolveGroup(const CliOptions& c) {
    HelpGroup group{"Presolve", {}};
    group.entries.push_back({"--[no-]presolve", "", "Presolve reductions", onOff(c.presolve)});
    const PresolveOptions lp = presolveDefaults(false, LpMode::Dual);
    const PresolveOptions mip = presolveDefaults(true, LpMode::Dual);
    for (std::size_t r = 0; r < kNumPresolveRuleFlags; ++r) {
        const auto& rule = kPresolveRuleFlags[r];
        group.entries.push_back(
            {"--[no-]presolve-" + std::string(rule.flag), "", kPresolveRuleTexts[r].second,
             rule.lp_only ? onOff(lp.*rule.option) : lpAndMip(lp.*rule.option, mip.*rule.option)});
    }
    group.entries.push_back({"--presolve-probing-time", "S",
                             "Time limit of --presolve-probing, in seconds. It stops on a count of "
                             "its work without one",
                             "none"});
    // Measured in #1114, see PresolveOptions::aggregator_fill_refusals.
    group.entries.push_back(
        {"--presolve-aggregator-refusals", "N",
         "Substitutions refused in a row, for adding too many entries, that end a pass of "
         "--presolve-aggregator (MIP). 300 solved more neural network verification models, but "
         "left a larger mean gap on the MIPLIB models it changes",
         number(mip.aggregator_fill_refusals)});
    return group;
}

HelpGroup dualSimplexGroup(const CliOptions& c) {
    const DualSimplexOptions lp;
    const DualSimplexOptions mip = DualSimplexOptions::mip();
    const char* const pricing[] = {"devex", "dse", "auto"};
    const char* const fallback[] = {"cost", "highs"};
    const char* const crash[] = {"off", "gub", "network"};
    const char* const scaling[] = {"auto", "equilibration", "geomean", "ruiz", "pow2"};
    return {
        "Dual simplex (LPs; on a MIP only --dual-option, "
        "--dual-retain-dse-weights and --dual-devex-stall-switch)",
        {
            {"--dual-option", "NAME=VALUE",
             "Set a DualSimplexOptions field by its name, after every other --dual option. "
             "Repeatable",
             ""},
            {"--dual-pricing", "auto|dse|devex",
             "Row pricing: auto is dual steepest edge with a fallback to Devex",
             nameOf(lp.pricing, pricing)},
            {"--dual-dse-fallback", "cost|highs",
             "When auto pricing falls back: by the share of work steepest edge takes, or by "
             "HiGHS's density and weight-error rule",
             nameOf(lp.dse_fallback_rule, fallback)},
            {"--dual-devex-stall-switch", "N",
             "Under auto pricing, return to steepest edge after N pivots on Devex. Negative is "
             "never",
             number(lp.devex_stall_dse_switch_pivots)},
            {"--dual-[no-]retain-dse-weights", "",
             "Keep the steepest edge weights across refactorizations and warm starts",
             lpAndMip(lp.retain_dse_weights, mip.retain_dse_weights)},
            {"--dual-[no-]dse-exact-pivot-weight", "",
             "Compute the leaving row's steepest edge weight exactly",
             onOff(lp.dse_exact_pivot_weight)},
            {"--dual-highs-devex-update", "", "HiGHS's update of the Devex weights",
             onOff(c.dual_highs_devex_update)},
            {"--dual-highs-devex-framework", "",
             "Reset the Devex framework when a weight is far off, as HiGHS, not every 200 pivots",
             onOff(c.dual_highs_devex_framework)},
            {"--dual-scaling", "auto|equilibration|geomean|ruiz|pow2", "Scaling of the LP",
             nameOf(lp.scaling_strategy, scaling)},
            {"--dual-[no-]box-phase1", "",
             "On a cold start that is dual infeasible, first solve the LP with every bound boxed",
             onOff(lp.box_phase1)},
            {"--dual-box-perturbation-scale", "S",
             "Scale of the cost perturbation in --dual-box-phase1",
             number(lp.box_phase1_cost_perturbation_scale)},
            {"--dual-triangular-crash", "off|gub|network",
             "Start from a triangular basis over disjoint rows (gub) or rows that form a network",
             nameOf(lp.triangular_crash, crash)},
            {"--dual-[no-]idiot-crash", "", "Flip bounds by a heuristic before the first pivot",
             onOff(c.dual_idiot_crash)},
            {"--dual-[no-]primal-devex", "", "Devex pricing in the primal pivots",
             onOff(lp.enable_primal_devex)},
            {"--dual-[no-]bfrt", "", "Bound flips in the ratio test", onOff(lp.bfrtEnabled())},
            {"--dual-bfrt-wide-only", "",
             "Bound flips on LPs with many more columns than rows only. Needs "
             "--dual-adaptive-bfrt under auto pricing",
             "off"},
            {"--dual-[no-]adaptive-bfrt", "",
             "Hold bound flips back until the primal infeasibility is high or stalls",
             onOff(lp.adaptiveBfrtEnabled())},
            {"--dual-[no-]sparse-flip-update", "",
             "Update the basic solution after bound flips with one sparse solve",
             onOff(lp.bfrt_sparse_flip_update)},
            {"--dual-lu-update", "pf|ft", "Basis update: product form or Forrest-Tomlin",
             lp.lu_forrest_tomlin ? "ft" : "pf"},
            {"--dual-lu-update-limit", "N",
             "Basis updates before a refactorization. 0 is automatic", number(lp.lu_update_limit)},
            {"--dual-lu-work-refactor", "R",
             "Refactorize once the updates' solve work reaches R times the factors'. 0 turns "
             "it off, negative is the solver's choice",
             number(lp.lu_work_refactor_ratio)},
            {"--dual-lu-ft-drop-tol", "T",
             "Drop entries below T from product form updates. 0 is the built-in tolerance",
             number(lp.lu_ft_drop_tolerance)},
            {"--dual-lu-dense-switch", "D",
             "Finish the factorization with a dense kernel from this density on",
             number(lp.lu_dense_switch_density)},
            {"--dual-lu-prepass", "on|off", "Pivot singletons before the general factorization",
             onOff(lp.lu_singleton_prepass)},
            {"--dual-lu-logical-first", "on|off", "Pivot the basis's unit columns first",
             onOff(lp.lu_logical_first)},
            {"--dual-lu-threshold-search", "on|off",
             "HiGHS's pivot search in factorizations of large bases",
             onOff(lp.lu_threshold_pivot_search)},
            {"--dual-dense-row-price", "", "Compute every pivot row by a dense scan",
             onOff(c.dual_dense_row_price)},
            {"--dual-[no-]row-price-nonbasic", "",
             "Compute the pivot row over the nonbasic columns only",
             onOff(lp.row_price_nonbasic_only)},
            {"--dual-final-dual-tol", "T",
             "Hold reduced costs to T at the final clean-up, below 1e-7. 0 turns it off",
             number(lp.final_dual_tolerance)},
            {"--dual-final-primal-tol", "T",
             "Hold rows and bounds to T at the final clean-up, below 1e-7. 0 turns it off",
             number(lp.final_primal_tolerance)},
            {"--dual-path-stats", "", "Print counters of the pivots after the solve",
             onOff(c.dual_path_stats)},
            {"--dual-work-times", "", "--dual-path-stats, with the time of each phase",
             onOff(c.dual_work_times)},
            {"--[no-]lp-folding", "",
             "Merge the rows and columns that colour refinement cannot tell apart",
             "on with the dual simplex, else off"},
            {"--lp-folding-crossover", "",
             "--lp-folding, then a crossover to a basis of the unfolded LP",
             onOff(c.lp_folding_crossover)},
            {"--lazy-rows", "",
             "Leave out rows that look slack, then add the violated ones and solve again",
             onOff(c.lazy_rows)},
            {"--sifting", "",
             "Solve over a subset of the columns, then add the best of the rest and solve again",
             onOff(c.sifting)},
            {"--sifting-give-up-share", "F",
             "Give sifting up once it holds this share of the columns. 0 turns the test off",
             number(c.sifting_give_up_share)},
            {"--sifting-give-up-iters", "F",
             "Give sifting up after this many iterations per row. 0 turns the test off",
             number(c.sifting_give_up_iters)},
            {"--sifting-trace", "", "Print a line per sifting round", onOff(c.sifting_trace)},
        }};
}

HelpGroup barrierGroup(const CliOptions& c) {
    const BarrierOptions b;
    const char* const orderings[] = {"auto", "amd", "nd", "cudss", "screened"};
    const char* const dualize[] = {"off", "on", "auto"};
    return {
        "Barrier (LPs, unless an option says otherwise)",
        {
            {"--barrier-ordering", "auto|amd|nd|cudss|screened",
             "Fill-reducing ordering. screened compares amd and nd; cudss is for the GPU. Also on "
             "a MIP",
             nameOf(c.barrier_ordering, orderings)},
            {"--barrier-ne", "dense|sparse",
             "Solve by the normal equations on the CPU only, factorized this way. By default the "
             "augmented system takes over if they fail",
             "sparse on the CPU"},
            {"--barrier-augmented", "", "Solve by the augmented system on the CPU only",
             onOff(c.barrier_augmented)},
            {"--barrier-ne-lower-updates", "",
             "Triangular BLAS updates in the sparse factorization",
             onOff(c.barrier_ne_lower_updates)},
            {"--barrier-dualize", "off|on|auto",
             "Solve the dual of the presolved LP. auto compares the estimated work. Also on a MIP",
             nameOf(c.barrier_dualize, dualize)},
            {"--barrier-dense-cols", "N",
             "Most dense columns the sparse CPU normal equations handle apart",
             number(c.barrier_dense_cols)},
            {"--barrier-gpu-dense-cols", "N",
             "Most dense columns the GPU normal equations handle apart",
             number(c.barrier_gpu_dense_cols)},
            {"--barrier-implicit-bounds", "",
             "Keep upper bounds and row ranges out of the constraint matrix",
             onOff(c.barrier_implicit_bounds)},
            {"--barrier-hsd", "", "The homogeneous self-dual model, on the CPU",
             onOff(c.barrier_hsd)},
            {"--barrier-initial-point", "auto|mehrotra|hipo",
             "Starting point. auto is Mehrotra's, with a run from HiPO's if both systems fail",
             "auto"},
            {"--barrier-gondzio", "N", "Most centrality correctors per iteration, on the CPU",
             number(c.barrier_gondzio)},
            {"--barrier-newton-refine", "N",
             "Refinement steps on the Newton system. Negative is the solver's choice",
             number(b.newton_refine_steps)},
            {"--barrier-[no-]crossover-pushes", "",
             "Push the solution towards a basis before the simplex clean-up",
             onOff(c.barrier_crossover_pushes)},
            {"--barrier-[no-]skip-probe", "",
             "After a stop short of tolerance, skip the cold check for infeasibility where the "
             "clean-up's point meets each side to 1e-11 * max(1, |side|)",
             onOff(c.barrier_skip_probe)},
        }};
}

HelpGroup pdlpGroup(const CliOptions& c) {
    const PdlpOptions& p = c.pdlp_options;
    return {"PDLP and the GPU",
            {
                {"--pdlp-opt-norm", "l2|linf", "Norm of the optimality test",
                 p.optimality_norm == PdlpOptimalityNorm::L2 ? "l2" : "linf"},
                {"--pdlp-restart-gap-decay", "F",
                 "Also restart once the duality gap falls by this factor, in (0, 1)", "off"},
                {"--pdlp-restart-kkt-decay", "F",
                 "Also restart once the KKT error falls by this factor, in (0, 1)", "off"},
                {"--pdlp-restart-first-step-anchor", "",
                 "Measure restarts from the first step of an epoch, not its first check",
                 onOff(p.restart_first_step_anchor)},
                {"--pdlp-adaptive-eval-frequency", "",
                 "Check convergence more or less often as the error falls",
                 onOff(p.adaptive_eval_frequency)},
                {"--[no-]gpu", "", "Let the barrier and PDLP use a GPU, where the build has one",
                 onOff(c.barrier_gpu)},
                {"--gpu-min-rows", "N", "Rows from which PDLP uses the GPU on an LP",
                 number(c.barrier_gpu_min_rows)},
                {"--gpu-min-nnz", "N", "Nonzeros from which PDLP uses the GPU on an LP",
                 number(c.barrier_gpu_min_nnz)},
            }};
}

HelpGroup cutGroup(const CliOptions& c) {
    const MipSolver& s = c.solver_defaults;
    const RootCutLimits limits = s.getRootCutLimits();
    const char* const efforts[] = {"off", "conservative", "aggressive", "auto"};
    return {
        "Cutting planes (MIP)",
        {
            {"--[no-]cuts", "", "Cutting planes", onOff(c.cuts_enabled)},
            {"--cut-effort", "conservative|auto|aggressive",
             "Cut limits and families. auto drops a family that does not pay",
             nameOf(c.cut_effort, efforts)},
            {"--root-cut-rounds", "N", "Most cut rounds at the root. 0 is the cut effort's limit",
             "by model size"},
            {"--root-cuts-per-round", "N",
             "Most cuts per root round, with --no-root-cut-orthogonal-selection. 0 is the cut "
             "effort's limit",
             number(limits.cuts_per_round)},
            {"--root-cuts-per-family", "N",
             "Most cuts of one family per root round, with --no-root-cut-orthogonal-selection. 0 "
             "is the cut effort's limit",
             number(limits.cuts_per_family)},
            {"--root-cut-time-share", "F",
             "Start root rounds after the first only within this share of the time limit. 0 is no "
             "limit",
             number(limits.time_share)},
            {"--[no-]root-cut-orthogonal-selection", "",
             "Install the violated root cuts that are nearly orthogonal to each other, best first",
             onOff(c.root_cut_orthogonal_selection)},
            {"--[no-]root-cut-recheck", "",
             "Rank cuts not yet installed again each round, with "
             "--no-root-cut-orthogonal-selection",
             onOff(c.root_cut_recheck)},
            {"--[no-]root-cut-retry-backoff", "",
             "Wait twice as long after each failed retry of a dropped cut family",
             onOff(c.root_cut_retry_backoff)},
            {"--[no-]root-cut-removal", "",
             "Take slack root cuts out of the LP and put them back where violated. One thread "
             "only",
             onOff(s.getRootCutRemoval())},
            {"--[no-]root-cut-cost-perturbation", "",
             "Perturb costs at the start of the LP solves after root cuts",
             onOff(s.getRootCutCostPerturbation())},
            {"--[no-]root-cut-stall-cost-perturbation", "",
             "Perturb costs in those solves only once they stall",
             onOff(s.getRootCutStallCostPerturbation())},
            {"--[no-]cut-strengthening", "", "Tighten cut coefficients against the global bounds",
             onOff(c.cut_strengthening)},
            {"--[no-]implied-integer-cuts", "",
             "Cuts treat a continuous column as integer if an equation makes it whole",
             onOff(c.implied_integer_cuts)},
            {"--[no-]path-cuts", "", "CMIR and path mixing cuts from paths of rows at the root",
             onOff(c.path_cuts)},
            {"--[no-]tableau-cuts", "", "Cover and CMIR cuts from simplex tableau rows at the root",
             onOff(c.tableau_cuts)},
            {"--[no-]clique-search", "", "Clique cuts from a search of the conflict graph",
             onOff(c.clique_search)},
            {"--[no-]row-variable-bounds", "",
             "Give the separators variable bounds read from rows, as x <= 384 y",
             onOff(c.row_variable_bounds)},
            {"--root-flow-cover", "", "Flow cover cuts at the root", onOff(c.root_flow_cover)},
            {"--root-aggregate-cuts", "", "CMIR and mixed cover cuts from single rows at the root",
             onOff(c.root_aggregate_cuts)},
            {"--cmir-delta-search", "", "Try more divisors in CMIR cuts",
             onOff(c.cmir_delta_search)},
            {"--modk-aggregation", "", "Mod-k cuts from sums of rows at the root",
             onOff(c.modk_aggregation)},
            {"--cutgen-covers", "",
             "Lifted covers too from the rows of --cmir-delta-search, --modk-aggregation and "
             "--path-cuts",
             onOff(c.cutgen_covers)},
            {"--implbd-probing", "",
             "Probe fractional binary columns at the root for implied bound cuts",
             onOff(c.implbd_probing)},
            {"--root-cut-propagation", "", "Propagate rows and cuts between root cut rounds",
             onOff(c.root_cut_propagation)},
            {"--root-cut-inference", "",
             "Propagate rows and cuts for implied bound cuts, with the cliques of --clique-table "
             "and the implications of --probing or --systematic-probing",
             onOff(c.root_cut_inference)},
            {"--root-inactive-cut-propagation", "", "Propagate cuts that are not in the LP too",
             onOff(c.root_inactive_cut_propagation)},
            {"--root-cut-propagation-row-budget", "N",
             "Row visits of that propagation in all. 0 is no limit",
             number(c.root_cut_propagation_row_budget)},
            {"--propagation-scheduler", "", "Propagate first what tightens most per unit of work",
             onOff(c.propagation_scheduler)},
            {"--root-cutoff-feedback", "", "Use bounds that the incumbent implies in separation",
             onOff(c.root_cutoff_feedback)},
            {"--[no-]tree-cuts", "", "Cuts at tree nodes", onOff(c.tree_cuts_enabled)},
            {"--tree-cut-propagation", "", "Propagate the new --tree-cuts and solve again",
             onOff(c.tree_cut_propagation)},
            {"--[no-]node-cuts", "",
             "Globally valid path cuts at tree nodes. One thread only; off with --tree-cuts, or "
             "with --reconvergence-cuts on a model with integer columns only",
             onOff(s.getNodeCuts())},
            {"--[no-]node-tableau-cuts", "", "Tableau cuts there too, with --node-cuts",
             onOff(s.getNodeTableauCuts())},
        }};
}

HelpGroup rootGroup(const CliOptions& c) {
    const MipSolver& s = c.solver_defaults;
    return {
        "Probing, restarts and learning at the root (MIP)",
        {
            {"--[no-]clique-table", "", "Conflict graph and clique table of the binary columns",
             onOff(s.isCliqueTableEnabled())},
            {"--clique-max-binaries", "N",
             "Most binary columns for the clique table. With --no-node-clique-propagation take "
             "2000: "
             "each step of a sub-MIP dive then reads the whole table",
             number(s.getCliqueMaxBinaries())},
            {"--[no-]clique-table-probing", "",
             "Add to the clique table what presolve's probing found, and clique cuts with "
             "complemented columns",
             onOff(s.getCliqueTableProbing())},
            {"--[no-]node-clique-propagation", "",
             "Propagate the clique table at every node before its LP",
             onOff(s.getNodeCliquePropagation())},
            {"--[no-]cutoff-probing", "",
             "Probe fractional binary columns under the incumbent's cutoff after the root",
             onOff(s.getCutoffProbing())},
            {"--cutoff-probing-work", "N", "Work limit of --cutoff-probing. 0 is no limit",
             number(static_cast<double>(s.getCutoffProbingWorkLimit()))},
            {"--[no-]root-restart", "",
             "Presolve and solve again when the root fixes enough integer columns",
             onOff(s.getRootRestart())},
            {"--early-root-restart", "", "Test for a restart before the root cut loop too",
             onOff(c.early_root_restart)},
            {"--[no-]restart-cuts", "", "Carry violated cuts over a --root-restart",
             onOff(s.getRestartCuts())},
            {"--root-fixing-after-heuristics", "",
             "Fix columns by the cutoff before the root sub-MIPs too",
             onOff(c.root_fixing_after_heuristics)},
            {"--[no-]probing", "", "Probe binary columns at the root", onOff(c.probing_enabled)},
            {"--probing-rounds", "N", "Rounds of --probing", number(s.getProbingMaxRounds())},
            {"--probing-probes", "N", "Probes per round of --probing",
             number(s.getProbingMaxProbesPerRound())},
            {"--probing-time", "S", "Time limit of --probing, in seconds",
             number(s.getProbingTimeLimit())},
            {"--probing-work", "N", "Work limit of --probing. 0 is no limit",
             number(static_cast<double>(s.getProbingWorkLimit()))},
            {"--[no-]probing-implications", "", "Use the implications of --probing in the tree",
             onOff(s.getProbingImplications())},
            {"--[no-]probing-vubs", "", "Use the variable bounds of --probing in cuts",
             onOff(s.getProbingVariableBounds())},
            {"--[no-]systematic-probing", "",
             "Probe binary columns once in column order, in place of --probing",
             onOff(c.systematic_probing)},
            {"--systematic-probing-pairs", "N", "Columns --systematic-probing probes at most",
             number(s.getSystematicProbingMaxPairs())},
            {"--systematic-probing-rows", "N", "Row visits per probe of --systematic-probing",
             number(s.getSystematicProbingRowsPerBranch())},
            {"--[no-]root-rapid-learning", "",
             "Search with propagation alone before the root LP, for bounds and conflicts",
             onOff(c.root_rapid_learning)},
            {"--root-rapid-learning-nodes", "N", "Nodes of --root-rapid-learning. 0 skips it",
             number(s.getRootRapidLearningMaxNodes())},
            {"--root-rapid-learning-rows", "N", "Row visits of --root-rapid-learning. 0 skips it",
             number(s.getRootRapidLearningRowBudget())},
            {"--[no-]root-lp-lookahead", "", "Probe short branching paths with LPs at the root",
             onOff(c.root_lp_lookahead)},
            {"--root-lp-lookahead-depth", "2|3", "Depth of --root-lp-lookahead",
             number(s.getRootLpLookaheadDepth())},
            {"--root-lp-lookahead-work", "N", "Work limit of --root-lp-lookahead. 0 skips it",
             number(s.getRootLpLookaheadWork())},
            {"--root-learning-allowance", "FRACTION WORK",
             "Let --systematic-probing, --root-rapid-learning and --root-lp-lookahead together "
             "take "
             "this share of the time limit, or this work without a limit",
             "off"},
        }};
}

HelpGroup heuristicGroup(const CliOptions& c) {
    const MipSolver& s = c.solver_defaults;
    return {
        "Primal heuristics (MIP)",
        {
            {"--[no-]pre-root-fj", "", "Feasibility jump before the root LP",
             onOff(s.getPreRootFeasibilityJumpEnabled())},
            {"--pre-root-fj-fresh-retries", "N", "More searches while it finds no point",
             number(s.getPreRootFeasibilityJumpFreshRetries())},
            {"--pre-root-fj-fresh-work", "N",
             "Work of each of those searches, times the matrix nonzeros",
             number(s.getPreRootFeasibilityJumpFreshWork())},
            {"--pre-root-fj-objective-work", "N",
             "Work to spend without a better point after the first, times the matrix nonzeros. 0 "
             "stops at the first",
             number(s.getPreRootFeasibilityJumpObjectiveWork())},
            {"--[no-]pre-root-local-mip", "",
             "LocalMIP, a local search, before the root LP when the jump finds no point",
             onOff(s.getPreRootLocalMipEnabled())},
            {"--pre-root-local-mip-work", "N",
             "Its work limit, in millions of nonzeros visited, and at most 200000 visits a "
             "nonzero",
             number(s.getPreRootLocalMipWork())},
            {"--[no-]pre-root-local-mip-improve", "",
             "Run it from the best point too, for a better one. Needs --pre-root-local-mip",
             onOff(s.getPreRootLocalMipImprove())},
            {"--[no-]pre-root-set-search", "",
             "A local search for set covering and partitioning models before the root LP, for a "
             "first point or a better one",
             onOff(s.getPreRootSetSearchEnabled())},
            {"--pre-root-set-search-work", "N",
             "Its work limit, in millions of nonzeros visited, and at most 30000 visits a nonzero "
             "and a tenth of the time left",
             number(s.getPreRootSetSearchWork())},
            {"--[no-]gpu-improve", "",
             "Search for better points on the GPU beside the solve, from its first point on. Needs "
             "a build with Metal; runs do not repeat exactly without --gpu-improve-repeatable",
             onOff(s.getGpuImproveEnabled())},
            {"--[no-]gpu-improve-lp-points", "",
             "Start that search from LP points of the root and the tree too. Needs --gpu-improve",
             onOff(s.getGpuImproveLpPointsEnabled())},
            {"--[no-]gpu-improve-repeatable", "",
             "Let that search and the solve take turns, so that a run that ends before its time "
             "limit repeats on the same device. Not with --parallel-mode opportunistic",
             onOff(s.getGpuImproveRepeatable())},
            {"--[no-]loaded-fj", "",
             "Feasibility jump on the model before presolve too. Needs --presolve and "
             "--pre-root-fj",
             onOff(s.getFeasibilityJumpBeforePresolve())},
            {"--[no-]pre-root-lpfree", "", "LP-free heuristics before the root LP",
             onOff(c.pre_root_lpfree)},
            {"--[no-]pre-root-lplight", "", "Heuristics with few LP iterations before the root LP",
             onOff(c.pre_root_lplight)},
            {"--pre-root-work", "W", "Work limit of those two", number(c.pre_root_work)},
            {"--pre-root-rounds", "N", "Most rounds of those two", number(c.pre_root_rounds)},
            {"--pre-root-no-early-stop", "", "Run those rounds even when they bring nothing",
             onOff(!c.pre_root_early_stop)},
            {"--pre-root-portfolio", "",
             "Pick among those two's heuristics by their success. Fixed order on more than one "
             "thread in the deterministic mode",
             onOff(c.pre_root_portfolio)},
            {"--pre-root-fixed", "", "Run them in a fixed order instead",
             onOff(!c.pre_root_portfolio)},
            {"--root-feasjump-restarts", "N", "Feasibility jump passes after the root LP, 0 to 4",
             number(HeuristicRuntimeConfig::kDefaultRootFeasibilityJumpRestarts)},
            {"--root-lp-rounding-iterations", "N",
             "Iterations of each LP that completes a rounding at the root. 0 skips the heuristic",
             number(s.getRootLpRoundingIterLimit())},
            {"--[no-]root-central-rounding", "",
             "Without a point, round the LP's analytic centre before the root LP, and from the "
             "LP's optimum towards it after",
             onOff(s.getRootCentralRoundingEnabled())},
            {"--root-heur-max-int-inf", "N",
             "Run the root's LP heuristics with at most this many fractional columns",
             number(c.root_heur_max_int_inf)},
            {"--root-heur-max-int-vars", "N", "And with at most this many integer columns",
             number(c.root_heur_max_int_vars)},
            {"--concurrent-root-heuristics", "", "Run the root heuristics on --threads threads",
             onOff(c.concurrent_root_heuristics)},
            {"--[no-]root-submip", "", "Neighbourhood searches by sub-MIP after the root",
             onOff(s.getRootSubMipsEnabled())},
            {"--[no-]submip-rens", "",
             "The RENS sub-MIP alone, with --no-root-submip and without an incumbent",
             onOff(s.getSubMipRensEnabled())},
            {"--[no-]submip-rins", "",
             "RINS sub-MIPs at the nodes of a tree on one thread. Off with --no-root-submip",
             onOff(s.getSubMipRinsEnabled())},
            {"--[no-]submip-rins-own-allowance", "",
             "Leave the root sub-MIPs' iterations out of the limit of --submip-rins",
             onOff(s.getSubMipRinsOwnAllowance())},
            {"--[no-]submip-rins-iteration-limit", "",
             "End a RINS sub-MIP once it has used up that limit",
             onOff(s.getSubMipRinsIterationLimit())},
            {"--submip-stall-nodes", "N",
             "End a sub-MIP after this many nodes without a better estimate. 0 is no limit",
             number(s.getSubMipStallNodes())},
            {"--submip-plunge-depth", "N",
             "Nodes to dive after a branching in the sub-MIPs, with or without an incumbent. 0 is "
             "off",
             number(s.getSubMipPlungeDepth())},
            {"--nested-submip-cut-rounds", "N",
             "Root cut rounds of sub-MIPs inside sub-MIPs, with path cuts and near-orthogonal "
             "selection. 0 gives them the cut loop of the other sub-MIPs. Only with "
             "--submip-defaults-share 0",
             number(s.getNestedSubMipCutRounds())},
            {"--submip-defaults-share", "S",
             "Give the root, RINS and nested sub-MIPs the root cuts, all but tableau cuts, the "
             "reductions and the branching rule of a whole solve, all but "
             "--probe-until-best-reliable. They build no clique table above 2000 binary columns. "
             "Their root cuts may use S times the work of the search so far, and at least 20 "
             "units. 0 is off",
             number(s.getSubMipDefaultsShare())},
        }};
}

HelpGroup branchingGroup(const CliOptions& c) {
    const MipSolver& s = c.solver_defaults;
    const char* const scores[] = {"max", "balanced", "product", "hybrid"};
    const char* const starts[] = {"basis", "factors", "factors-and-weights"};
    const char* const cutoff[] = {"off", "record", "on"};
    return {
        "Branching (MIP)",
        {
            {"--branch-score", "max|balanced|product|hybrid",
             "How a column's two gains make one score. hybrid adds conflict, cutoff and inference "
             "terms to the product",
             nameOf(c.branch_score_mode, scores)},
            {"--[no-]balanced-branch-score", "",
             "--branch-score balanced; with no-, --branch-score max",
             onOff(c.branch_score_mode == BranchScoreMode::Balanced)},
            {"--strong-branch-reliability", "N",
             "Samples on each side from which a column needs no strong branching",
             number(s.getStrongBranchReliability())},
            {"--[no-]strong-branch-lp-budget", "",
             "Hold strong branching to a share of the search's LP iterations",
             onOff(c.strong_branch_lp_budget)},
            {"--[no-]strong-branch-budget-by-yield", "",
             "Raise that share while probes change the choice or close a side, else lower it",
             onOff(c.strong_branch_budget_by_yield)},
            {"--probe-start", "basis|factors|factors-and-weights",
             "What a strong branching LP takes over from the node's LP",
             nameOf(c.probe_start, starts)},
            {"--[no-]probe-until-best-reliable", "",
             "Below the root, probe until the best column is reliable. Needs "
             "--strong-branch-lp-budget",
             onOff(s.getProbeUntilBestReliable())},
            {"--[no-]probe-every-unreliable", "", "Below the root, probe every unreliable column",
             onOff(c.probe_every_unreliable)},
            {"--[no-]probe-rivals", "",
             "Below the root, probe the columns whose past gains may still beat the best one's",
             onOff(c.probe_rivals)},
            {"--[no-]tighten-refuted-sides", "",
             "When a probe refutes a side, tighten the bound and solve the node again",
             onOff(c.tighten_refuted_sides)},
            {"--[no-]tree-pseudocosts", "", "Learn pseudocosts from solved child nodes",
             onOff(c.tree_pseudocosts)},
            {"--tree-branch-lookahead-probes", "N",
             "LPs to look one level further at close candidates. Serial tree",
             number(c.tree_branch_lookahead_probes)},
            {"--[no-]conflict-branch-override", "",
             "Branch on the column of highest conflict activity. No effect with --branch-score "
             "hybrid",
             onOff(c.conflict_branch_override)},
            {"--[no-]conflict-activity-branching", "",
             "Weigh the scores by conflict activity instead. Serial tree",
             onOff(c.conflict_activity_branching)},
            {"--inference-branch-score", "",
             "Prefer a near-best column whose branchings propagate more. Serial tree",
             onOff(c.inference_branch_score)},
            {"--branch-cutoff-score", "off|record|on",
             "Prefer a near-best column whose branchings are cut off more. Serial tree",
             nameOf(c.branch_cutoff_score, cutoff)},
            {"--sos1-native-branching", "", "Branch on SOS1 sets directly",
             onOff(c.sos1_native_branching)},
            {"--sos2-native-branching", "", "Branch on SOS2 sets directly",
             onOff(c.sos2_native_branching)},
            {"--sos2-adjacent-intervals", "", "Model SOS2 sets with one binary per interval",
             onOff(c.sos2_adjacent_intervals)},
            {"--sos2-propagation", "", "Fix columns outside a native SOS2 set's support",
             onOff(c.sos2_propagation)},
        }};
}

HelpGroup treeGroup(const CliOptions& c) {
    const MipSolver& s = c.solver_defaults;
    return {
        "Tree search (MIP)",
        {
            {"--search-stable, --search-default, --search-aggressive", "",
             "How far the search leans on strong branching, estimates and restarts",
             "default on one thread, else aggressive"},
            {"--serial-node-policy", "best-first|best-estimate|depth-biased|hybrid-estimate",
             "Order of the serial tree's queue", "the search profile's"},
            {"--best-bound-interval", "N",
             "Take a best-bound node at least once in N picks. 0 is off. Serial tree",
             number(s.getBestBoundInterval())},
            {"--plunge-depth", "N",
             "Nodes to dive after a branching, once there is an incumbent or with "
             "--no-incumbent-dive. 0 is off. Serial tree",
             number(s.getPlungeMaxDepth())},
            {"--no-plunge", "", "--plunge-depth 0", ""},
            {"--plunge-bound-quotient", "Q",
             "Do not dive into a node whose bound is this far behind the best, relatively",
             number(s.getPlungeBoundQuotient())},
            {"--plunge-gap-quotient", "Q",
             "Measure that as a share of the gap instead, once there is an incumbent",
             s.getPlungeGapQuotient() ? number(*s.getPlungeGapQuotient()) : "off"},
            {"--incumbent-dive", "NODES",
             "Until there is an incumbent, dive for about this many nodes at a time. Serial tree",
             number(s.getIncumbentDive())},
            {"--no-incumbent-dive", "", "--incumbent-dive 0", ""},
            {"--compact-node-queue", "", "A node queue that takes less memory",
             onOff(c.compact_node_queue)},
            {"--[no-]inherit-bounds", "", "Start a node from the bounds its parent tightened",
             onOff(c.inherit_bounds)},
            {"--[no-]lp-objective-cutoff", "",
             "Stop a node's LP once its bound is no better than the incumbent",
             onOff(c.lp_objective_cutoff)},
            {"--[no-]objective-integrality", "",
             "Where the objective's values form a grid, prune at the next of them and round the "
             "final bound to the grid",
             onOff(c.objective_integrality)},
            {"--[no-]objective-propagation", "", "Propagate the incumbent's cutoff as a row",
             onOff(s.getObjectivePropagationEnabled())},
            {"--[no-]pre-lp-propagation", "", "Propagate rows to prune nodes before their LP",
             onOff(c.pre_lp_propagation)},
            {"--[no-]pre-lp-propagation-bounds", "",
             "Keep the bounds of integer columns that propagating rows before a node's LP finds",
             onOff(c.pre_lp_propagation_bounds)},
            {"--[no-]implied-integer-bounds", "",
             "Round the bounds of a continuous column if an equation makes it whole",
             onOff(c.implied_integer_bounds)},
            {"--[no-]implied-integer-branching", "",
             "Branch also on a continuous column if an equation makes it whole",
             onOff(c.implied_integer_branching)},
            {"--[no-]tree-presolve", "",
             "Presolve at some tree nodes of models with integer columns only",
             onOff(c.tree_presolve_enabled)},
            {"--[no-]tree-presolve-auto", "", "Set its controls from the model",
             onOff(c.tree_presolve_auto)},
            {"--tree-presolve-max-depth", "N", "Deepest node it runs at",
             number(c.tree_presolve_max_depth)},
            {"--tree-presolve-min-frac", "N",
             "Run it also at a node with this many fractional columns. No effect on small binary "
             "models with --tree-presolve-auto",
             number(c.tree_presolve_min_frac)},
            {"--tree-presolve-depth-frequency", "N", "Run it at every Nth depth",
             number(c.tree_presolve_depth_frequency)},
            {"--no-symmetry", "",
             "Turn symmetry handling off. It is " + onOff(c.symmetry_enabled) + " by default", ""},
            {"--symmetry-detect", "",
             "Detect general symmetry on the presolved model and print what it finds. The solve "
             "does not use it; its time counts against --time-limit",
             onOff(c.symmetry_detect)},
            {"--[no-]orbital-fixing", "",
             "Detect general symmetry on the presolved model and use it in the tree: at each node, "
             "fix the columns that symmetry maps onto a column branched to its lower bound. When "
             "on, it replaces the symmetry handling that --no-symmetry turns off, and runs with or "
             "without --no-symmetry",
             onOff(c.orbital_fixing)},
            {"--[no-]orbitopal-fixing", "",
             "Detect full orbitopes on the presolved model and use them in the tree: at each node, "
             "fix what keeps each orbitope's columns sorted on the rows branched on. With "
             "--orbital-fixing, that handles the rest of the symmetry. Like it, it replaces the "
             "symmetry handling that --no-symmetry turns off",
             onOff(c.orbitopal_fixing)},
            {"--[no-]symmetry-fixing", "",
             "Detect general symmetry on the presolved model and fix columns by it before the "
             "root LP: of columns that symmetry maps onto each other, the first is one or all "
             "are zero. Runs with or without the symmetry handling above",
             onOff(c.symmetry_fixing)},
        }};
}

HelpGroup conflictGroup(const CliOptions& c) {
    return {
        "Conflicts and restarts in the tree (MIP)",
        {
            {"--[no-]conflicts", "", "Learn conflicts from infeasible nodes",
             onOff(c.conflicts_enabled)},
            {"--[no-]conflict-watches", "", "Index conflicts by watched bounds. Serial tree",
             onOff(c.conflict_watches)},
            {"--[no-]bound-conflict-learning", "",
             "Learn 1-UIP conflicts of bound changes. More than one thread needs "
             "--parallel-conflicts",
             onOff(c.solver_defaults.getBoundConflictLearningEnabled())},
            {"--[no-]conflict-ray-shortening", "",
             "Shorten conflicts with the LP's infeasibility proof",
             onOff(c.conflict_ray_shortening)},
            {"--[no-]conflict-lp-proofs", "",
             "Learn from LP proofs of infeasibility and cutoff. Serial tree",
             onOff(c.conflict_lp_proofs)},
            {"--conflict-lp-proof-budget", "S",
             "Cap the work of those LP proofs at share S of the nodes' work, per kind; none "
             "for no cap",
             number(c.solver_defaults.getConflictLpProofBudget())},
            {"--[no-]reconvergence-cuts", "",
             "Add reconvergence cuts of binary conflicts. Serial tree",
             onOff(c.reconvergence_cuts)},
            {"--conflict-restart-threshold", "N",
             "Restart the serial tree at this much conflict activity. 0 is off",
             number(c.conflict_restart_threshold)},
            {"--[no-]geometric-restarts", "", "Double the nodes between restarts each time",
             onOff(c.geometric_restarts)},
            {"--[no-]incumbent-guided-restarts", "",
             "After a restart, first take a node that holds the incumbent",
             onOff(c.incumbent_guided_restarts)},
            {"--[no-]restart-branch-diversification", "",
             "After a restart, perturb the branching scores by --seed",
             onOff(c.restart_branch_diversification)},
            {"--restart-overhead-allowance", "FRACTION WORK",
             "Let restarts take this share of the time limit, or this work without a limit", "off"},
        }};
}

HelpGroup parallelGroup(const CliOptions& c) {
    return {
        "Parallel search (MIP)",
        {
            {"--parallel-mode", "deterministic|opportunistic",
             "deterministic repeats its search run to run, unless a time limit ends it or one of "
             "its stages",
             c.parallel_mode == ParallelMode::Deterministic ? "deterministic" : "opportunistic"},
            {"--heur-deterministic, --heur-opportunistic", "", "Same as --parallel-mode", ""},
            {"--[no-]deterministic-batch-branching", "",
             "Branch by the pseudocosts at a batch's start. Off, more than one thread does not "
             "repeat",
             onOff(c.deterministic_batch_branching)},
            {"--persistent-tree-workers", "", "Keep idle workers waiting, in opportunistic mode",
             onOff(c.persistent_tree_workers)},
            {"--deterministic-tree-presolve", "", "--tree-presolve in the deterministic mode too",
             onOff(c.deterministic_tree_presolve)},
            {"--parallel-conflicts", "", "Learn conflicts on more than one thread",
             onOff(c.parallel_conflicts)},
            {"--parallel-tree-cuts", "", "Share --tree-cuts between the threads",
             onOff(c.parallel_tree_cuts)},
            {"--parallel-root-cuts", "", "Start each thread's LP with the root's cuts",
             onOff(c.parallel_root_cuts)},
            {"--parallel-strong-branching", "", "Strong branching on idle threads",
             onOff(c.parallel_strong_branching)},
            {"--portfolio-arms", "K",
             "Split the threads into K searches of the tree that differ in their settings. 0 is "
             "off",
             number(c.portfolio_arms)},
        }};
}

HelpGroup refinementGroup(const CliOptions& c) {
    const char* const modes[] = {"off", "auto", "on"};
    return {"Refinement of the root LP's solution (MIP)",
            {
                {"--exact-refine-off, --exact-refine-auto, --exact-refine-on", "",
                 "Check the solution in higher precision and repair it: never, when it misses "
                 "--exact-warning-tol, or always",
                 nameOf(c.exact_refine_mode, modes)},
                {"--exact-rational-check, --exact-no-rational-check", "",
                 "Also check it with every number rounded to a common denominator",
                 onOff(c.exact_rational_check)},
                {"--exact-warning-tol", "T", "Violation from which auto refines",
                 number(c.exact_warning_tol)},
                {"--exact-cert-tol", "T", "Violation at which the repair stops",
                 number(c.exact_cert_tol)},
                {"--exact-max-rounds", "N", "Refinement rounds", number(c.exact_max_rounds)},
                {"--exact-repair-passes", "N", "Repair passes per round",
                 number(c.exact_repair_passes)},
                {"--exact-rational-scale", "S", "That denominator", number(c.exact_rational_scale)},
            }};
}

HelpGroup statisticsGroup(const CliOptions& c) {
    return {
        "Output for experiments",
        {
            {"--log-incumbents", "", "Log each new incumbent", onOff(c.log_incumbents)},
            {"--print-backend", "", "Print the backend that solved the LP, under --quiet too",
             onOff(c.print_backend)},
            {"--print-conflict-bench-stats", "", "Print conflict counters. Serial tree",
             onOff(c.print_conflict_bench_stats)},
            {"--print-rapid-learning-bench-stats", "",
             "Print counters of --root-rapid-learning. Serial tree",
             onOff(c.print_rapid_learning_bench_stats)},
            {"--print-det-heur-gate", "", "Print how often the deterministic heuristics ran",
             onOff(c.print_det_heur_gate)},
            {"--directional-inference", "", "Measure the propagation of each child. Serial tree",
             onOff(c.directional_inference)},
            {"--branch-subtree-history", "", "Record the size of closed subtrees. Serial tree",
             onOff(c.branch_subtree_history)},
            {"--inference-branch-coverage", "",
             "Measure how many candidates have propagation samples. Serial tree",
             onOff(c.inference_branch_coverage)},
            {"--branch-cutoff-stats", "", "Count the children that are cut off. Serial tree",
             onOff(c.branch_cutoff_stats)},
            {"--branch-dual-degeneracy", "", "Measure dual degeneracy at branchings. Serial tree",
             onOff(c.branch_dual_degeneracy)},
        }};
}

HelpGroup generalGroup(const CliOptions& c) {
    return {
        "General",
        {
            {"-h, --help", "", "Print this text", ""},
            {"--version", "", "Print the version", ""},
            {"--format", "auto|mps|lp",
             "Format of the model file. auto reads LP if the name ends in .lp, before any .gz or "
             ".bz2, else MPS",
             "auto"},
            {"--time-limit", "S", "Limit in seconds of --clock",
             number(c.solver_defaults.getTimeLimit()) + " on a MIP, none on an LP"},
            {"--clock", "wall|cpu",
             "Clock of every time limit and logged time. cpu is the process's CPU time, summed "
             "over its threads, which a loaded machine does not run up; GPU work is not in it",
             c.cpu_clock ? "cpu" : "wall"},
            {"--threads", "N", "Threads of the MIP search, and of the BLAS of an LP's barrier",
             number(c.num_threads)},
            {"--gap-tol", "G", "Relative optimality gap at which a MIP is solved",
             number(c.gap_tol)},
            {"--node-limit", "N", "Branch-and-bound nodes", number(c.node_limit)},
            {"--objective-cutoff", "V",
             "Look only for points of a MIP strictly better than V. Infeasible then means there "
             "are none",
             "none"},
            {"--seed", "N", "Seed of the heuristics and of ties",
             number(static_cast<double>(c.heuristic_seed))},
            {"--relax-integrality", "", "Solve the LP relaxation of a MIP",
             onOff(c.relax_integrality)},
            {"--verbose, --quiet", "", "Print the progress of the solve, or only its result",
             c.verbose ? "verbose" : "quiet"},
            {"--write-solution", "FILE",
             "Write the status, the objective and a \"name value\" line per column", ""},
        }};
}

HelpGroup methodGroup(const CliOptions& c) {
    return {
        "LP method (an LP, or a MIP's root)",
        {
            {"--dual", "", "Dual simplex", onOff(c.lp_mode == LpMode::Dual)},
            {"--barrier", "", "Interior point method with crossover",
             onOff(c.lp_mode == LpMode::Barrier)},
            {"--pdlp", "", "First-order primal-dual method", onOff(c.lp_mode == LpMode::Pdlp)},
            {"--concurrent-root", "", "Race the methods", onOff(c.lp_mode == LpMode::Concurrent)},
            {"--root-lp-folding", "",
             "Where a MIP's root reaches its work cap and folding, as --lp-folding does it, drops "
             "a tenth of the nonzeros, start afresh from the folded LP's optimum. Few models reach "
             "the default cap and fold that far",
             onOff(c.root_lp_folding)},
            {"--root-lp-work-cap", "N",
             "Work after which a MIP's root dual simplex, or an LP of the root's RENS dive, starts "
             "afresh on an LP's defaults, in the root, RINS and nested sub-MIPs too. 0 is no cap",
             std::to_string(c.solver_defaults.getRootLpWorkCap())},
        }};
}

/// The spellings in `names`, each "[no-]" as two.
std::vector<std::string> spellings(std::string_view names) {
    std::vector<std::string> out;
    while (!names.empty()) {
        const std::size_t comma = names.find(", ");
        const std::string name(names.substr(0, comma));
        names = comma == std::string_view::npos ? std::string_view{} : names.substr(comma + 2);
        constexpr std::string_view kNo = "[no-]";
        const std::size_t at = name.find(kNo);
        if (at == std::string::npos) {
            out.push_back(name);
            continue;
        }
        out.push_back(name.substr(0, at) + name.substr(at + kNo.size()));
        out.push_back(name.substr(0, at) + "no-" + name.substr(at + kNo.size()));
    }
    return out;
}

constexpr std::size_t kTextColumn = 42;
constexpr std::size_t kLineWidth = 100;

/// Print `left`, then `text` from kTextColumn on, wrapped at kLineWidth.
void printEntry(std::FILE* out, const std::string& left, std::string_view text) {
    std::string line = "  " + left;
    if (line.size() + 2 > kTextColumn) {
        std::fprintf(out, "%s\n", line.c_str());
        line.clear();
    }
    line.resize(kTextColumn, ' ');
    bool first = true;
    while (!text.empty()) {
        const std::size_t space = text.find(' ');
        const std::string_view word = text.substr(0, space);
        text = space == std::string_view::npos ? std::string_view{} : text.substr(space + 1);
        if (!first && line.size() + 1 + word.size() > kLineWidth) {
            std::fprintf(out, "%s\n", line.c_str());
            line.assign(kTextColumn, ' ');
            first = true;
        }
        if (!first) {
            line += ' ';
        }
        line += word;
        first = false;
    }
    std::fprintf(out, "%s\n", line.c_str());
}

}  // namespace

std::vector<HelpGroup> helpGroups() {
    const CliOptions c;
    return {generalGroup(c),  methodGroup(c),    presolveGroup(c),   cutGroup(c),
            rootGroup(c),     heuristicGroup(c), branchingGroup(c),  treeGroup(c),
            conflictGroup(c), parallelGroup(c),  refinementGroup(c), dualSimplexGroup(c),
            barrierGroup(c),  pdlpGroup(c),      statisticsGroup(c)};
}

int optionValueCount(const std::vector<HelpGroup>& groups, std::string_view arg) {
    for (const HelpGroup& group : groups) {
        for (const HelpEntry& entry : group.entries) {
            for (const std::string& name : spellings(entry.names)) {
                if (name == arg) {
                    return entry.value.empty()
                               ? 0
                               : 1 + static_cast<int>(std::ranges::count(entry.value, ' '));
                }
            }
        }
    }
    return -1;
}

void printHelp(std::FILE* out, const std::vector<HelpGroup>& groups) {
    std::fprintf(
        out,
        "Usage: mipx-solve <model-file> [options]\n"
        "\n"
        "Solve the LP or MIP in an MPS or LP file. --[no-]x stands for --x and --no-x; the "
        "last one\n"
        "given wins.\n");
    for (const HelpGroup& group : groups) {
        std::fprintf(out, "\n%s:\n", group.title.c_str());
        for (const HelpEntry& entry : group.entries) {
            std::string text = entry.text;
            if (!entry.default_value.empty()) {
                text += " (default " + entry.default_value + ")";
            }
            printEntry(out, entry.value.empty() ? entry.names : entry.names + " " + entry.value,
                       text);
        }
    }
    std::fprintf(out,
                 "\n"
                 "The presolve defaults of an LP are those under --dual. Under --barrier on the "
                 "CPU: %s.\n"
                 "Under --pdlp, --concurrent-root or a --barrier that may use the GPU: %s.\n",
                 presolveDifferences(presolveDefaults(false, LpMode::Barrier)).c_str(),
                 presolveDifferences(presolveDefaults(false, LpMode::Pdlp)).c_str());
}

}  // namespace mipx::cli
