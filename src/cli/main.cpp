#include "../io/file_suffix.h"
#include "mipx/barrier.h"
#include "mipx/deadline.h"
#include "mipx/dual_simplex.h"
#include "mipx/dual_simplex_option_names.h"
#include "mipx/io.h"
#include "mipx/lazy_rows.h"
#include "mipx/logger.h"
#include "mipx/lp_folding.h"
#include "mipx/mip_solver.h"
#include "mipx/pdlp.h"
#include "mipx/presolve.h"
#include "mipx/sifting.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

/// The presolve rules that mipx-solve turns on with --presolve-<flag> and
/// off with --no-presolve-<flag> (#574). Each default is presolveDefaults()'s.
struct PresolveRuleFlag {
    std::string_view flag;
    bool mipx::PresolveOptions::* option;
    /// Does nothing on a MIP: left out of the rules switched off there.
    bool lp_only = false;
};

constexpr PresolveRuleFlag kPresolveRuleFlags[] = {
    {"forcing-rows", &mipx::PresolveOptions::enable_forcing_rows},
    {"dual-fixing", &mipx::PresolveOptions::enable_dual_fixing},
    {"coeff-tightening", &mipx::PresolveOptions::enable_coefficient_tightening},
    {"integer-row-strengthening", &mipx::PresolveOptions::enable_integer_row_strengthening},
    {"aggregator", &mipx::PresolveOptions::enable_aggregator},
    {"free-col-substitution", &mipx::PresolveOptions::enable_free_col_substitution},
    {"zero-cost-singletons", &mipx::PresolveOptions::enable_zero_cost_singletons},
    {"dominated-columns", &mipx::PresolveOptions::enable_dominated_columns, true},
    {"dependent-equations", &mipx::PresolveOptions::enable_dependent_equations, true},
    {"dual-implied-equations", &mipx::PresolveOptions::enable_dual_implied_equations, true},
    {"implied-equations", &mipx::PresolveOptions::enable_implied_equations},
    {"proven-implied-equations", &mipx::PresolveOptions::enable_proven_implied_equations},
    {"column-gap-implied-equations", &mipx::PresolveOptions::enable_column_gap_implied_equations},
    {"parallel-cols", &mipx::PresolveOptions::enable_parallel_cols},
    {"parallel-row-intersection", &mipx::PresolveOptions::enable_parallel_row_intersection},
    {"equation-probing", &mipx::PresolveOptions::enable_equation_probing},
    {"parity-fixing", &mipx::PresolveOptions::enable_parity_fixing},
    {"pairwise-dominated-columns", &mipx::PresolveOptions::enable_pairwise_dominated_columns},
    {"late-rounds", &mipx::PresolveOptions::enable_late_rounds},
    {"doubleton-fill-in", &mipx::PresolveOptions::enable_doubleton_fill_in},
    {"doubleton-cancellation", &mipx::PresolveOptions::enable_doubleton_cancellation},
    {"aggregator-cancellation", &mipx::PresolveOptions::enable_aggregator_cancellation},
    {"sparsify", &mipx::PresolveOptions::enable_sparsify},
    {"size-gate", &mipx::PresolveOptions::enable_size_gate},
    {"skip-bound-only-rounds", &mipx::PresolveOptions::skip_bound_only_rounds, true},
    {"extended-dual-fixing", &mipx::PresolveOptions::enable_extended_dual_fixing},
    {"single-equation-dual-fixing", &mipx::PresolveOptions::enable_single_equation_dual_fixing},
    {"dual-fixing-substitution", &mipx::PresolveOptions::enable_dual_fixing_substitution},
    {"dual-fixing-complement", &mipx::PresolveOptions::enable_dual_fixing_complement},
    {"enumeration", &mipx::PresolveOptions::enable_enumeration},
    {"enumeration-clique-merging", &mipx::PresolveOptions::enumeration_clique_merging},
    {"probing", &mipx::PresolveOptions::enable_probing},
};

constexpr std::size_t kNumPresolveRuleFlags = std::size(kPresolveRuleFlags);

/// The kPresolveRuleFlags rules the command line set, by table index; unset
/// ones take the problem type's default.
using PresolveRuleSettings = std::array<std::optional<bool>, kNumPresolveRuleFlags>;

/// The kPresolveRuleFlags rules that are `on` in `options` and not in
/// `defaults`, space-separated; empty when none is. Without `lp_only_rules`,
/// those that only run on LPs are left out.
std::string formatPresolveRuleFlags(const mipx::PresolveOptions& options,
                                    const mipx::PresolveOptions& defaults, bool on,
                                    bool lp_only_rules) {
    std::string out;
    for (const auto& rule : kPresolveRuleFlags) {
        if (options.*rule.option == on && defaults.*rule.option != on &&
            (lp_only_rules || !rule.lp_only)) {
            if (!out.empty()) {
                out += ' ';
            }
            out += rule.flag;
        }
    }
    return out;
}

/// Record the rule `arg` names in `settings`; false when it names none.
bool parsePresolveRuleFlag(std::string_view arg, PresolveRuleSettings& settings) {
    const bool on = !arg.starts_with("--no-");
    const std::string_view prefix = on ? "--presolve-" : "--no-presolve-";
    if (!arg.starts_with(prefix)) {
        return false;
    }
    arg.remove_prefix(prefix.size());
    for (std::size_t r = 0; r < kNumPresolveRuleFlags; ++r) {
        if (arg == kPresolveRuleFlags[r].flag) {
            settings[r] = on;
            return true;
        }
    }
    return false;
}

/// The method --dual, --barrier, --pdlp or --concurrent-root picks.
enum class LpMode { Dual, Barrier, Pdlp, Concurrent };

/// The default presolve options: PresolveOptions::mip() on a MIP,
/// PresolveOptions::dualSimplex() on an LP the dual simplex solves (#846),
/// PresolveOptions::barrier() on one the barrier solves without its GPU loop
/// (#865), and PresolveOptions' own on any other LP.
mipx::PresolveOptions presolveDefaults(bool mip, LpMode method, bool barrier_may_use_gpu = false) {
    if (mip) {
        return mipx::PresolveOptions::mip();
    }
    switch (method) {
        case LpMode::Dual:
            return mipx::PresolveOptions::dualSimplex();
        case LpMode::Barrier:
            if (!barrier_may_use_gpu) {
                return mipx::PresolveOptions::barrier();
            }
            break;
        case LpMode::Pdlp:
        case LpMode::Concurrent:
            break;
    }
    return {};
}

/// The presolve options a solve starts from: `options`, its
/// presolveDefaults(), with --legacy-lp-defaults's rules from
/// PresolveOptions::legacy(), and the command line's `settings` over both,
/// whatever their order.
mipx::PresolveOptions resolvePresolveRules(bool mip, mipx::PresolveOptions options, bool legacy,
                                           const PresolveRuleSettings& settings) {
    // A MIP takes only the rules whose member default legacy() changes.
    const mipx::PresolveOptions lp_defaults = mip ? mipx::PresolveOptions{} : options;
    const mipx::PresolveOptions legacy_defaults = mipx::PresolveOptions::legacy();
    for (std::size_t r = 0; r < kNumPresolveRuleFlags; ++r) {
        const auto option = kPresolveRuleFlags[r].option;
        if (settings[r]) {
            options.*option = *settings[r];
        } else if (legacy && legacy_defaults.*option != lp_defaults.*option) {
            options.*option = legacy_defaults.*option;
        }
    }
    return options;
}

/// The kPresolveRuleFlags rules whose setting in `options` differs from an LP's
/// default under the dual simplex, each as "<flag> on|off", comma-separated;
/// "none" when none does.
std::string formatPresolveDefaults(const mipx::PresolveOptions& options) {
    const mipx::PresolveOptions dual_defaults = mipx::PresolveOptions::dualSimplex();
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

void printUsage(FILE* out) {
    std::fprintf(out,
                 "Usage: mipx-solve <model-file> [--format auto|mps|lp] "
                 "[--threads N] [--time-limit S] "
                 "[--node-limit N] [--compact-node-queue] [--gap-tol G] [--objective-cutoff V] "
                 "[--no-cuts|--cuts] "
                 "[--no-presolve|--presolve] [--barrier|--pdlp|--dual|--concurrent-root] "
                 "[--conflicts|--no-conflicts] "
                 "[--conflict-watches|--no-conflict-watches] "
                 "[--conflict-activity-branching|--no-conflict-activity-branching] "
                 "[--conflict-branch-override|--no-conflict-branch-override] "
                 "[--conflict-restart-threshold N] "
                 "[--geometric-restarts|--no-geometric-restarts] "
                 "[--incumbent-guided-restarts|--no-incumbent-guided-restarts] "
                 "[--restart-branch-diversification|--no-restart-branch-diversification] "
                 "[--restart-overhead-allowance FRACTION WORK] "
                 "[--bound-conflict-learning|--no-bound-conflict-learning] "
                 "[--reconvergence-cuts|--no-reconvergence-cuts] "
                 "[--conflict-ray-shortening|--no-conflict-ray-shortening] "
                 "[--conflict-lp-proofs|--no-conflict-lp-proofs] "
                 "[--lp-objective-cutoff|--no-lp-objective-cutoff] "
                 "[--print-conflict-bench-stats (serial)] "
                 "[--print-rapid-learning-bench-stats (verbose serial)] "
                 "[--log-incumbents (verbose)] "
                 "[--pre-lp-propagation|--no-pre-lp-propagation] "
                 "[--pre-lp-propagation-bounds|--no-pre-lp-propagation-bounds] "
                 "[--tree-presolve|--no-tree-presolve] "
                 "[--deterministic-tree-presolve (deterministic TBB tree)] "
                 "[--parallel-conflicts (TBB tree, both parallel modes)] "
                 "[--tree-presolve-auto|--no-tree-presolve-auto] "
                 "[--tree-presolve-max-depth N] "
                 "[--tree-presolve-min-frac N] "
                 "[--tree-presolve-depth-frequency N] "
                 "[--tree-cuts|--no-tree-cuts] [--tree-cut-propagation] "
                 "[--parallel-tree-cuts (TBB tree)] "
                 "[--parallel-root-cuts (TBB tree)] "
                 "[--parallel-strong-branching (TBB tree)] "
                 "[--portfolio-arms K (TBB tree; racing or lockstep arms, off by default)] "
                 "[--concurrent-root-heuristics (root heuristics on --threads threads)] "
                 "[--objective-propagation|--no-objective-propagation] "
                 "[--objective-integrality|--no-objective-integrality] "
                 "[--tree-pseudocosts|--no-tree-pseudocosts] "
                 "[--balanced-branch-score|--no-balanced-branch-score] "
                 "[--branch-score max|balanced|product|hybrid "
                 "(last score option wins, default max)] "
                 "[--probe-start basis|factors|factors-and-weights (default factors)] "
                 "[--strong-branch-lp-budget|--no-strong-branch-lp-budget] "
                 "[--probe-until-best-reliable|--no-probe-until-best-reliable] "
                 "[--probe-every-unreliable|--no-probe-every-unreliable] "
                 "[--strong-branch-reliability <n>] "
                 "[--tighten-refuted-sides|--no-tighten-refuted-sides] "
                 "[--inherit-bounds|--no-inherit-bounds] "
                 "[--directional-inference (serial tree)] "
                 "[--branch-subtree-history (serial tree without restarts)] "
                 "[--inference-branch-coverage (serial tree)] "
                 "[--inference-branch-score (serial tree)] "
                 "[--branch-cutoff-stats (serial tree)] "
                 "[--branch-dual-degeneracy (serial tree)] "
                 "[--branch-cutoff-score off|record|on (serial tree)] "
                 "[--serial-node-policy best-first|best-estimate|depth-biased|hybrid-estimate] "
                 "[--best-bound-interval N (serial tree)] "
                 "[--cut-strengthening|--no-cut-strengthening] "
                 "[--cut-effort conservative|auto|aggressive] [--root-cut-rounds N] "
                 "[--root-cuts-per-round N] [--root-cuts-per-family N] "
                 "[--root-cut-time-share F] [--root-cut-recheck|--no-root-cut-recheck] "
                 "[--root-cut-orthogonal-selection|--no-root-cut-orthogonal-selection] "
                 "[--root-cut-retry-backoff|--no-root-cut-retry-backoff] "
                 "[--root-fixing-after-heuristics] "
                 "[--root-cut-propagation] "
                 "[--root-cut-inference] "
                 "[--root-inactive-cut-propagation] "
                 "[--root-cut-propagation-row-budget N] [--root-flow-cover] "
                 "[--root-aggregate-cuts] [--cmir-delta-search] [--implbd-probing] "
                 "[--cutoff-probing|--no-cutoff-probing] [--cutoff-probing-work N] "
                 "[--root-restart|--no-root-restart] [--early-root-restart] "
                 "[--restart-cuts|--no-restart-cuts] "
                 "[--root-cut-removal|--no-root-cut-removal (one thread only)] "
                 "[--root-cut-cost-perturbation|--no-root-cut-cost-perturbation] "
                 "[--root-cut-stall-cost-perturbation|--no-root-cut-stall-cost-perturbation] "
                 "[--node-cuts|--no-node-cuts (one thread only)] "
                 "[--node-tableau-cuts|--no-node-tableau-cuts (with --node-cuts)] "
                 "[--tableau-cuts|--no-tableau-cuts] "
                 "[--clique-search|--no-clique-search] "
                 "[--row-variable-bounds|--no-row-variable-bounds] "
                 "[--modk-aggregation] [--path-cuts|--no-path-cuts] [--cutgen-covers] "
                 "[--root-cutoff-feedback] [--propagation-scheduler] "
                 "[--sos2-adjacent-intervals|--sos2-native-branching] "
                 "[--sos1-native-branching] "
                 "[--sos2-propagation] "
                 "[--probing|--no-probing] [--probing-rounds N] [--probing-probes N] "
                 "[--probing-time S] [--probing-work N] "
                 "[--probing-implications|--no-probing-implications] "
                 "[--probing-vubs|--no-probing-vubs] "
                 "[--systematic-probing|--no-systematic-probing] "
                 "[--systematic-probing-pairs N] [--systematic-probing-rows N] "
                 "[--root-rapid-learning|--no-root-rapid-learning] "
                 "[--root-rapid-learning-nodes N] [--root-rapid-learning-rows N] "
                 "[--root-lp-lookahead|--no-root-lp-lookahead] "
                 "[--root-lp-lookahead-depth 2|3] [--root-lp-lookahead-work N] "
                 "[--root-learning-allowance FRACTION WORK] "
                 "[--tree-branch-lookahead-probes N (serial tree)] "
                 "[--presolve-probing-time S] "
                 "[--clique-table|--no-clique-table] [--clique-max-binaries N] "
                 "[--plunge-depth N|--no-plunge] [--plunge-bound-quotient Q] "
                 "[--plunge-gap-quotient Q] "
                 "[--incumbent-dive NODES|--no-incumbent-dive] "
                 "[--presolve-forcing-rows|--no-presolve-forcing-rows] "
                 "[--presolve-dual-fixing|--no-presolve-dual-fixing] "
                 "[--presolve-coeff-tightening|--no-presolve-coeff-tightening] "
                 "[--presolve-integer-row-strengthening|"
                 "--no-presolve-integer-row-strengthening] "
                 "[--presolve-aggregator|--no-presolve-aggregator] "
                 "[--presolve-free-col-substitution|--no-presolve-free-col-substitution] "
                 "[--presolve-zero-cost-singletons|--no-presolve-zero-cost-singletons] "
                 "[--presolve-dominated-columns|--no-presolve-dominated-columns] "
                 "[--presolve-dependent-equations|--no-presolve-dependent-equations] "
                 "[--presolve-dual-implied-equations|--no-presolve-dual-implied-equations] "
                 "[--presolve-implied-equations|--no-presolve-implied-equations] "
                 "[--presolve-proven-implied-equations|"
                 "--no-presolve-proven-implied-equations] "
                 "[--presolve-column-gap-implied-equations|"
                 "--no-presolve-column-gap-implied-equations] "
                 "[--presolve-parallel-cols|--no-presolve-parallel-cols] "
                 "[--presolve-parallel-row-intersection|"
                 "--no-presolve-parallel-row-intersection] "
                 "[--presolve-equation-probing|--no-presolve-equation-probing] "
                 "[--presolve-parity-fixing|--no-presolve-parity-fixing] "
                 "[--presolve-pairwise-dominated-columns|"
                 "--no-presolve-pairwise-dominated-columns] "
                 "[--presolve-late-rounds|--no-presolve-late-rounds] "
                 "[--presolve-doubleton-fill-in|--no-presolve-doubleton-fill-in] "
                 "[--presolve-doubleton-cancellation|--no-presolve-doubleton-cancellation] "
                 "[--presolve-aggregator-cancellation|--no-presolve-aggregator-cancellation] "
                 "[--presolve-sparsify|--no-presolve-sparsify] "
                 "[--presolve-size-gate|--no-presolve-size-gate] "
                 "[--presolve-skip-bound-only-rounds|--no-presolve-skip-bound-only-rounds] "
                 "[--presolve-extended-dual-fixing|--no-presolve-extended-dual-fixing] "
                 "[--presolve-single-equation-dual-fixing|"
                 "--no-presolve-single-equation-dual-fixing] "
                 "[--presolve-dual-fixing-substitution|"
                 "--no-presolve-dual-fixing-substitution] "
                 "[--presolve-dual-fixing-complement|--no-presolve-dual-fixing-complement] "
                 "[--presolve-enumeration|--no-presolve-enumeration] "
                 "[--presolve-enumeration-clique-merging|"
                 "--no-presolve-enumeration-clique-merging] "
                 "[--presolve-probing|--no-presolve-probing] "
                 "[--parallel-mode deterministic|opportunistic] [--seed N] "
                 "[--persistent-tree-workers (opportunistic TBB tree)] "
                 "[--deterministic-batch-branching|--no-deterministic-batch-branching "
                 "(deterministic TBB tree)] "
                 "[--heur-deterministic|--heur-opportunistic] "
                 "[--root-feasjump-restarts N] [--root-lp-rounding-iterations N] "
                 "[--pre-root-fj|--no-pre-root-fj] "
                 "[--pre-root-fj-fresh-retries N] "
                 "[--pre-root-fj-fresh-work N] "
                 "[--pre-root-fj-objective-work N] "
                 "[--loaded-fj|--no-loaded-fj] "
                 "[--submip-rens|--no-submip-rens] "
                 "[--root-submip|--no-root-submip] "
                 "[--submip-rins|--no-submip-rins (serial tree)] "
                 "[--submip-rins-own-allowance|--no-submip-rins-own-allowance] "
                 "[--submip-rins-iteration-limit|--no-submip-rins-iteration-limit] "
                 "[--submip-stall-nodes N] "
                 "[--submip-plunge-depth N] "
                 "[--nested-submip-cut-rounds N] "
                 "[--pre-root-lpfree|--no-pre-root-lpfree] [--pre-root-work W] "
                 "[--pre-root-rounds N] [--pre-root-no-early-stop] "
                 "[--pre-root-lplight|--no-pre-root-lplight] "
                 "[--pre-root-portfolio|--pre-root-fixed] [--no-symmetry] "
                 "[--exact-refine-off|--exact-refine-auto|--exact-refine-on] "
                 "[--exact-rational-check|--exact-no-rational-check] "
                 "[--exact-warning-tol T] [--exact-cert-tol T] "
                 "[--exact-max-rounds N] [--exact-repair-passes N] "
                 "[--exact-rational-scale S] "
                 "[--dual-idiot-crash|--dual-no-idiot-crash] "
                 "[--dual-triangular-crash off|gub|network] "
                 "[--dual-primal-devex|--dual-no-primal-devex] "
                 "[--dual-box-phase1|--dual-no-box-phase1] [--dual-box-perturbation-scale S] "
                 "[--dual-scaling auto|equilibration|geomean|ruiz|pow2] "
                 "[--dual-pricing auto|dse|devex] [--dual-dse-fallback cost|highs] "
                 "[--dual-highs-devex-update] [--dual-highs-devex-framework] "
                 "[--dual-bfrt|--dual-no-bfrt|--dual-bfrt-wide-only] "
                 "[--dual-adaptive-bfrt|--dual-no-adaptive-bfrt] "
                 "[--dual-sparse-flip-update|--dual-no-sparse-flip-update] "
                 "[--dual-lu-update-limit N] [--dual-lu-update pf|ft] "
                 "[--dual-lu-ft-drop-tol T] [--dual-lu-dense-switch D] "
                 "[--dual-lu-prepass on|off] [--dual-lu-batched-buckets on|off] "
                 "[--dual-lu-fast-setup on|off] [--dual-lu-skip-empty-buckets on|off] "
                 "[--dual-lu-threshold-search on|off] "
                 "[--dual-lu-logical-first on|off] "
                 "[--dual-lu-work-refactor R] "
                 "[--dual-dense-row-price] "
                 "[--dual-row-price-actual-work] "
                 "[--dual-row-price-nonbasic|--dual-no-row-price-nonbasic] "
                 "[--dual-retain-dse-weights|--dual-no-retain-dse-weights] "
                 "[--dual-dse-exact-pivot-weight|--dual-no-dse-exact-pivot-weight] "
                 "[--dual-devex-stall-switch N] "
                 "[--dual-chuzr-division-free] "
                 "[--dual-final-dual-tol T] "
                 "[--dual-final-primal-tol T] "
                 "[--dual-fused-update-passes|--dual-no-fused-update-passes] "
                 "[--dual-fused-chuzc|--dual-no-fused-chuzc] "
                 "[--dual-option NAME=VALUE]... "
                 "[--legacy-lp-defaults] [--dual-path-stats] [--dual-work-times] "
                 "[--lp-folding|--no-lp-folding] [--lp-folding-crossover] "
                 "[--lazy-rows] "
                 "[--sifting] [--sifting-give-up-share F] [--sifting-give-up-iters F] "
                 "[--sifting-trace] "
                 "[--search-stable|--search-default|--search-aggressive] "
                 "[--root-heur-max-int-inf N] [--root-heur-max-int-vars N] "
                 "[--pdlp-opt-norm l2|linf] [--pdlp-restart-gap-decay F] "
                 "[--pdlp-restart-kkt-decay F] [--pdlp-adaptive-eval-frequency] "
                 "[--pdlp-restart-first-step-anchor] "
                 "[--barrier-ordering auto|amd|nd|cudss|screened] [--barrier-ne dense|sparse] "
                 "[--barrier-augmented] [--barrier-ne-lower-updates] "
                 "[--barrier-dualize off|on|auto] "
                 "[--barrier-dense-cols N] [--barrier-implicit-bounds] [--barrier-gondzio N] "
                 "[--barrier-newton-refine N] "
                 "[--barrier-gpu-dense-cols N] "
                 "[--barrier-hsd] [--barrier-initial-point auto|mehrotra|hipo] "
                 "[--barrier-crossover-pushes] "
                 "[--gpu|--no-gpu] [--gpu-min-rows N] [--gpu-min-nnz N] "
                 "[--relax-integrality] "
                 "[--verbose|--quiet] [--print-backend] [--print-det-heur-gate] "
                 "[--write-solution FILE]\n"
                 "\n"
                 "--write-solution writes the status, the objective and the point, one "
                 "\"name value\"\n"
                 "line per column of the model as loaded, the values in %%.17g. Only an "
                 "LP's optimum,\n"
                 "or a MIP's incumbent, carries a point.\n"
                 "\n"
                 "--objective-cutoff looks only for a MIP's points strictly better than V, "
                 "in the\n"
                 "model's sense. Infeasible then means that there are none, to the gap "
                 "tolerance.\n"
                 "\n"
                 "The model file is read as MPS unless it ends in .lp, "
                 "ignoring any .gz/.bz2\n"
                 "compression suffix. --format overrides that choice.\n"
                 "\n"
                 "--parallel-mode deterministic, the default, repeats its search run to "
                 "run unless\n"
                 "a time limit ends it or one of its stages, such as --probing-time. "
                 "With\n"
                 "--no-deterministic-batch-branching it does not repeat on more than one "
                 "thread.\n"
                 "\n"
                 "--legacy-lp-defaults restores the LP and presolve defaults before "
                 "#609 (#677's\n"
                 "column-gap implied-equation test stays on). On a MIP\n"
                 "it changes nothing: the dual simplex keeps them there anyway, and "
                 "presolve\n"
                 "keeps a MIP's own defaults.\n"
                 "The flags given beside it still apply, whatever the order.\n"
                 "\n"
                 "--dual-bfrt-wide-only restores the flips the defaults before #609 had "
                 "on wide LPs\n"
                 "only together with --dual-adaptive-bfrt: under --dual-pricing auto the "
                 "gate that\n"
                 "holds them back is off.\n");
    std::fprintf(out,
                 "\n"
                 "Presolve rules whose default differs on a MIP from an LP's: %s.\n"
                 "On an LP under --barrier on the CPU: %s.\n"
                 "On an LP under --pdlp, --concurrent-root or a --barrier that may use the GPU: "
                 "%s.\n",
                 formatPresolveDefaults(presolveDefaults(true, LpMode::Dual)).c_str(),
                 formatPresolveDefaults(presolveDefaults(false, LpMode::Barrier)).c_str(),
                 formatPresolveDefaults(presolveDefaults(false, LpMode::Pdlp)).c_str());
}

/// --write-solution: the summary's status and objective, then one
/// "name value" line per column of the model as loaded, so a caller can
/// check the point against that model itself (#672). Values are %.17g, which
/// reads back as the same double. With no point, no column lines follow.
/// Returns false when the file cannot be written.
bool writeSolution(const std::string& path, const char* status, std::optional<double> objective,
                   const mipx::LpProblem& model, const std::vector<mipx::Real>* point) {
    FILE* out = std::fopen(path.c_str(), "w");
    if (out == nullptr) {
        return false;
    }
    std::fprintf(out, "Status: %s\n", status);
    if (objective) {
        std::fprintf(out, "Objective: %.17g\n", *objective);
    } else {
        std::fprintf(out, "Objective: none\n");
    }
    const mipx::Index n = point != nullptr ? model.num_cols : 0;
    std::fprintf(out, "Columns: %d\n", static_cast<int>(n));
    for (mipx::Index j = 0; j < n; ++j) {
        const auto at = static_cast<std::size_t>(j);
        const std::string name =
            at < model.col_names.size() ? model.col_names[at] : "C" + std::to_string(j);
        std::fprintf(out, "%s %.17g\n", name.c_str(), (*point)[at]);
    }
    const bool failed = std::ferror(out) != 0;
    return std::fclose(out) == 0 && !failed;
}

// `option` takes the value given on the command line, if one was.
template <typename T>
void setIfGiven(T& option, const std::optional<T>& given) {
    if (given) {
        option = *given;
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 2) {
        printUsage(stdout);
        return 1;
    }
    if (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h") {
        printUsage(stdout);
        return 0;
    }

    std::string filename = argv[1];
    mipx::ModelFormat model_format = mipx::ModelFormat::Auto;
    int num_threads = 1;
    double time_limit = -1.0;  // negative = use solver default
    mipx::Int node_limit = mipx::MipSolver::kDefaultNodeLimit;
    double gap_tol = 1e-4;
    std::optional<mipx::Real> objective_cutoff;
    bool verbose = true;
    bool print_backend = false;
    bool print_det_heur_gate = false;
    std::string solution_file;  ///< --write-solution; empty: none written.
    bool presolve = true;
    PresolveRuleSettings presolve_rules;  ///< The kPresolveRuleFlags rules set.
    bool cuts_enabled = true;
    LpMode lp_mode = LpMode::Dual;
    bool barrier_gpu = true;
    mipx::BarrierOrdering barrier_ordering = mipx::BarrierOrdering::Auto;
    bool barrier_crossover_pushes = false;
    mipx::BarrierDualize barrier_dualize = mipx::BarrierDualize::Off;
    // --barrier-ne's backend; unset, the GPU or the CPU default.
    std::optional<mipx::BarrierAlgorithm> barrier_ne;
    bool barrier_ne_lower_updates = false;
    bool barrier_augmented = false;
    mipx::Int barrier_dense_cols = mipx::BarrierOptions{}.ne_max_dense_cols;
    mipx::Int barrier_gpu_dense_cols = mipx::BarrierOptions{}.gpu_ne_max_dense_cols;
    bool barrier_implicit_bounds = false;
    bool barrier_hsd = false;
    auto barrier_initial_point = mipx::BarrierInitialPoint::Auto;
    mipx::Int barrier_gondzio = 0;
    mipx::Int barrier_newton_refine = mipx::BarrierOptions{}.newton_refine_steps;
    mipx::PdlpOptions pdlp_options;
    bool relax_integrality = false;
    mipx::Int barrier_gpu_min_rows = 512;
    mipx::Int barrier_gpu_min_nnz = 10000;
    mipx::ParallelMode parallel_mode = mipx::ParallelMode::Deterministic;
    bool persistent_tree_workers = false;
    bool deterministic_batch_branching = true;
    uint64_t heuristic_seed = 1;
    mipx::Int root_heur_max_int_inf = 12;
    mipx::Int root_heur_max_int_vars = 96;
    std::optional<mipx::Int> root_feasjump_restarts;
    std::optional<mipx::Int> root_lp_rounding_iterations;
    std::optional<bool> pre_root_fj;
    std::optional<mipx::Int> pre_root_fj_fresh_retries;
    std::optional<mipx::Int> pre_root_fj_fresh_work;
    std::optional<mipx::Int> pre_root_fj_objective_work;
    std::optional<bool> loaded_fj;
    std::optional<bool> submip_rens;
    std::optional<bool> root_submip;
    std::optional<bool> submip_rins;
    std::optional<bool> submip_rins_own_allowance;
    std::optional<bool> submip_rins_iteration_limit;
    std::optional<mipx::Int> submip_stall_nodes;
    std::optional<mipx::Int> submip_plunge_depth;
    std::optional<mipx::Int> nested_submip_cut_rounds;
    bool pre_root_lpfree = false;
    double pre_root_work = 5.0e4;
    mipx::Int pre_root_rounds = 24;
    bool pre_root_early_stop = true;
    bool pre_root_lplight = false;
    bool pre_root_portfolio = true;
    bool conflicts_enabled = true;
    bool conflict_watches = false;
    bool conflict_activity_branching = false;
    bool conflict_branch_override = true;
    mipx::Int conflict_restart_threshold = 0;
    bool geometric_restarts = false;
    bool incumbent_guided_restarts = false;
    bool restart_branch_diversification = false;
    std::optional<mipx::MipOverheadLimit> restart_overhead_allowance;
    std::optional<mipx::MipOverheadLimit> root_learning_allowance;
    bool bound_conflict_learning = false;
    bool reconvergence_cuts = false;
    bool conflict_ray_shortening = false;
    bool conflict_lp_proofs = false;
    bool lp_objective_cutoff = true;
    mipx::ProbeStart probe_start = mipx::ProbeStart::Factors;
    bool probe_until_best_reliable = false;
    bool probe_every_unreliable = false;
    std::optional<int> strong_branch_reliability;
    bool tighten_refuted_sides = false;
    bool print_conflict_bench_stats = false;
    bool print_rapid_learning_bench_stats = false;
    bool log_incumbents = false;
    bool pre_lp_propagation = false;
    bool pre_lp_propagation_bounds = false;
    bool tree_presolve_enabled = true;
    bool deterministic_tree_presolve = false;
    bool parallel_conflicts = false;
    bool parallel_tree_cuts = false;
    bool parallel_root_cuts = false;
    bool parallel_strong_branching = false;
    mipx::Int portfolio_arms = 0;
    bool concurrent_root_heuristics = false;
    bool tree_presolve_auto = true;
    mipx::Int tree_presolve_max_depth = 24;
    mipx::Int tree_presolve_min_frac = 8;
    mipx::Int tree_presolve_depth_frequency = 3;
    bool tree_cuts_enabled = false;
    bool tree_cut_propagation = false;
    std::optional<bool> objective_propagation;
    bool tree_pseudocosts = true;
    bool directional_inference = false;
    bool branch_subtree_history = false;
    bool inference_branch_coverage = false;
    bool inference_branch_score = false;
    bool branch_cutoff_stats = false;
    bool branch_dual_degeneracy = false;
    auto branch_cutoff_score = mipx::BranchCutoffScoreMode::Off;
    std::optional<mipx::NodePolicy> serial_node_policy;
    const char* serial_node_policy_name = nullptr;
    bool compact_node_queue = false;
    bool cut_strengthening = false;
    bool root_cut_recheck = true;
    // The solver's own defaults, so that the two cannot drift apart (#874).
    const mipx::MipSolver solver_defaults;
    auto branch_score_mode = solver_defaults.getBranchScoreMode();
    bool strong_branch_lp_budget = solver_defaults.getStrongBranchLpBudgetEnabled();
    bool inherit_bounds = solver_defaults.getInheritBoundsEnabled();
    bool objective_integrality = solver_defaults.getObjectiveIntegralityEnabled();
    bool root_cut_orthogonal_selection = solver_defaults.getRootCutOrthogonalSelection();
    bool root_cut_retry_backoff = solver_defaults.getRootCutRetryBackoff();
    mipx::CutEffortMode cut_effort = mipx::CutEffortMode::Auto;
    // Each root cut limit given; the rest stay the solver's (#778).
    std::optional<mipx::Int> root_cut_rounds;
    std::optional<mipx::Int> root_cuts_per_round;
    std::optional<mipx::Int> root_cuts_per_family;
    std::optional<double> root_cut_time_share;
    bool root_cut_propagation = false;
    bool root_cut_inference = false;
    bool root_inactive_cut_propagation = false;
    bool root_cutoff_feedback = false;
    bool propagation_scheduler = false;
    mipx::Int root_cut_propagation_row_budget = 0;
    bool root_flow_cover = false;
    bool root_aggregate_cuts = false;
    bool cmir_delta_search = false;
    bool implbd_probing = false;
    bool modk_aggregation = false;
    bool path_cuts = true;
    bool tableau_cuts = solver_defaults.getCutFamilyConfig().tableau;
    bool clique_search = solver_defaults.getCutFamilyConfig().clique_search;
    bool row_variable_bounds = solver_defaults.getRowVariableBounds();
    bool cutgen_covers = false;
    bool sos2_adjacent_intervals = false;
    bool sos1_native_branching = false;
    bool sos2_native_branching = false;
    bool sos2_propagation = false;
    // Left unset, each keeps the solver's own default, so a run without
    // these flags is unchanged.
    std::optional<bool> cutoff_probing;
    std::optional<std::uint64_t> cutoff_probing_work;
    std::optional<bool> root_restart;
    bool early_root_restart = false;
    bool root_fixing_after_heuristics = false;
    std::optional<bool> restart_cuts;
    std::optional<bool> root_cut_removal;
    std::optional<bool> root_cut_cost_perturbation;
    std::optional<bool> root_cut_stall_cost_perturbation;
    bool node_cuts = false;
    bool node_tableau_cuts = false;
    bool probing_enabled = false;
    std::optional<mipx::Int> probing_rounds;
    std::optional<mipx::Int> probing_probes;
    std::optional<double> probing_time;
    std::optional<std::uint64_t> probing_work;
    std::optional<bool> probing_implications;
    std::optional<bool> probing_vubs;
    bool systematic_probing = false;
    std::optional<mipx::Int> systematic_probing_pairs;
    std::optional<mipx::Int> systematic_probing_rows;
    bool root_rapid_learning = false;
    std::optional<mipx::Int> rapid_learning_nodes;
    std::optional<mipx::Int> rapid_learning_rows;
    bool root_lp_lookahead = false;
    std::optional<mipx::Int> root_lp_lookahead_depth;
    std::optional<mipx::Int> root_lp_lookahead_work;
    mipx::Int tree_branch_lookahead_probes = 0;
    std::optional<double> presolve_probing_time;
    std::optional<bool> clique_table_enabled;
    std::optional<mipx::Int> clique_max_binaries;
    std::optional<mipx::Int> plunge_depth;
    std::optional<double> plunge_bound_quotient;
    std::optional<double> plunge_gap_quotient;
    std::optional<mipx::Int> best_bound_interval;
    std::optional<mipx::Int> incumbent_dive;
    mipx::SearchProfile search_profile = mipx::SearchProfile::Default;
    bool search_profile_explicit = false;
    bool symmetry_enabled = true;
    mipx::ExactRefinementMode exact_refine_mode = mipx::ExactRefinementMode::Off;
    bool exact_rational_check = false;
    double exact_warning_tol = 1e-7;
    double exact_cert_tol = 1e-8;
    mipx::Int exact_max_rounds = 2;
    mipx::Int exact_repair_passes = 2;
    double exact_rational_scale = 1.0e6;
    // The LP defaults before #609, under any flag given beside it.
    bool legacy_lp_defaults = false;
    bool dual_idiot_crash = false;
    mipx::TriangularCrash dual_triangular_crash = mipx::TriangularCrash::Off;
    int dual_primal_devex_override = -1;  // -1: keep the solver's default
    std::optional<bool> dual_box_phase1;
    std::optional<mipx::ScalingStrategy> dual_scaling;  // unset: the solver's default
    std::optional<mipx::PricingStrategy> dual_pricing;  // unset: the solver's default
    std::optional<mipx::DseFallbackRule> dual_dse_fallback;
    bool dual_highs_devex_update = false;
    bool dual_highs_devex_framework = false;
    // 0: off, 1: on every LP, 2: on wide LPs only; unset: the solver's default.
    std::optional<int> dual_bfrt;
    std::optional<bool> dual_adaptive_bfrt;
    std::optional<bool> dual_sparse_flip_update;
    mipx::Int dual_lu_update_limit = std::numeric_limits<mipx::Int>::min();
    std::optional<bool> dual_lu_forrest_tomlin;
    mipx::Real dual_lu_ft_drop_tolerance = std::numeric_limits<mipx::Real>::quiet_NaN();
    std::optional<mipx::Real> dual_lu_dense_switch_density;
    std::optional<bool> dual_lu_singleton_prepass;
    std::optional<bool> dual_lu_batched_bucket_moves;
    std::optional<bool> dual_lu_fast_setup;
    std::optional<bool> dual_lu_skip_empty_buckets;
    std::optional<bool> dual_lu_threshold_pivot_search;
    std::optional<bool> dual_lu_logical_first;
    std::optional<mipx::Real> dual_lu_work_refactor_ratio;
    mipx::Real dual_box_perturbation_scale = std::numeric_limits<mipx::Real>::quiet_NaN();
    // Forces the dense pivot-row assembly (DualSimplexOptions::force_dense_pivot_row),
    // so the hyper-sparse row price can be benchmarked against it (#178).
    bool dual_dense_row_price = false;
    // Charges the row price its actual work (DualSimplexOptions::row_price_actual_work, #379).
    bool dual_row_price_actual_work = false;
    // Times each phase of the second work counter (#622); implies the
    // counter, which --dual-path-stats turns on alone.
    bool dual_work_times = false;
    // Prices the row over nonbasic columns only (DualSimplexOptions::row_price_nonbasic_only,
    // #549).
    std::optional<bool> dual_row_price_nonbasic;
    // The DSE bundle's kept and exact pivot weights, on in an LP's defaults
    // since #666 and off in a MIP's.
    std::optional<bool> dual_retain_dse_weights;
    // DualSimplexOptions::devex_stall_dse_switch_pivots (#712).
    std::optional<mipx::Int> dual_devex_stall_switch;
    std::optional<bool> dual_dse_exact_pivot_weight;
    std::optional<double> dual_final_dual_tol;
    std::optional<double> dual_final_primal_tol;
    bool dual_chuzr_division_free = false;
    std::optional<bool> dual_fused_update_passes;
    // Fuses CHUZC's passes over the candidates (DualSimplexOptions::fused_chuzc, #586).
    std::optional<bool> dual_fused_chuzc;
    // --dual-option NAME=VALUE (#779): any DualSimplexOptions field by its
    // name, applied in order over every other dual flag, on an LP solve and
    // on the options a MIP's LPs start from (#811).
    std::vector<std::string> dual_option_assignments;
    // The report lines' settings as the LP solve has them, --dual-option's
    // included.
    auto reportedDualOptions = [&] {
        mipx::DualSimplexOptions o;
        o.triangular_crash = dual_triangular_crash;
        o.devex_highs_update = dual_highs_devex_update;
        o.devex_highs_framework = dual_highs_devex_framework;
        for (const auto& assignment : dual_option_assignments) {
            (void)mipx::setDualSimplexOption(o, assignment);
        }
        return o;
    };
    // Prints every dual simplex path counter (degeneracy, perturbation,
    // flips, refactors by cause) after an LP solve, for comparing the pivot
    // path with HiGHS's (#589).
    bool dual_path_stats = false;
    // Merges the rows and columns of an LP that colour refinement cannot tell
    // apart, after presolve (foldLp, #612). Unset, it is on for the dual
    // simplex and off for the other LP methods and under --legacy-lp-defaults
    // (#826: on #667's panel folding made the dual simplex faster overall,
    // with the same answers; the others were not measured).
    std::optional<bool> lp_folding;
    // With lp_folding, crosses over from the lifted point and reduced costs
    // to a basis of the unfolded LP (crossoverLifted, #654).
    bool lp_folding_crossover = false;
    // Solves LPs with lazy rows (solveLazyRows, #617); the dual simplex only.
    bool lazy_rows = false;
    // Solves LPs by sifting (solveSifting, #628); the dual simplex only. The
    // give-up guard's two thresholds (0 turns one off) and a line per round.
    bool sifting = false;
    mipx::Real sifting_give_up_share = mipx::SiftingOptions{}.give_up_column_share;
    mipx::Real sifting_give_up_iters = mipx::SiftingOptions{}.give_up_iterations_per_row;
    bool sifting_trace = false;

    for (int i = 2; i < argc; ++i) {
        legacy_lp_defaults |= std::string_view(argv[i]) == "--legacy-lp-defaults";
    }

    // Parse optional arguments.
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--threads" && i + 1 < argc) {
            num_threads = std::atoi(argv[++i]);
        } else if (arg == "--time-limit" && i + 1 < argc) {
            time_limit = std::atof(argv[++i]);
        } else if (arg == "--node-limit" && i + 1 < argc) {
            node_limit = static_cast<mipx::Int>(std::atoll(argv[++i]));
        } else if (arg == "--compact-node-queue") {
            compact_node_queue = true;
        } else if (arg == "--gap-tol" && i + 1 < argc) {
            gap_tol = std::atof(argv[++i]);
        } else if (arg == "--objective-cutoff" && i + 1 < argc) {
            char* end = nullptr;
            const mipx::Real value = std::strtod(argv[++i], &end);
            if (end == argv[i] || *end != '\0' || !std::isfinite(value)) {
                std::fprintf(stderr,
                             "Invalid --objective-cutoff value: %s (expected a finite number)\n",
                             argv[i]);
                return 1;
            }
            objective_cutoff = value;
        } else if (arg == "--no-cuts") {
            cuts_enabled = false;
        } else if (arg == "--cuts") {
            cuts_enabled = true;
        } else if (arg == "--no-presolve") {
            presolve = false;
        } else if (arg == "--presolve") {
            presolve = true;
        } else if (arg == "--conflicts") {
            conflicts_enabled = true;
        } else if (arg == "--no-conflicts") {
            conflicts_enabled = false;
        } else if (arg == "--conflict-watches") {
            conflict_watches = true;
        } else if (arg == "--no-conflict-watches") {
            conflict_watches = false;
        } else if (arg == "--conflict-activity-branching") {
            conflict_activity_branching = true;
        } else if (arg == "--no-conflict-activity-branching") {
            conflict_activity_branching = false;
        } else if (arg == "--conflict-branch-override") {
            conflict_branch_override = true;
        } else if (arg == "--no-conflict-branch-override") {
            conflict_branch_override = false;
        } else if (arg == "--conflict-restart-threshold" && i + 1 < argc) {
            const std::string_view value = argv[++i];
            const char* end = value.data() + value.size();
            const auto [parsed, ec] =
                std::from_chars(value.data(), end, conflict_restart_threshold);
            if (ec != std::errc{} || parsed != end || conflict_restart_threshold < 0) {
                std::fprintf(stderr,
                             "--conflict-restart-threshold requires a nonnegative integer\n");
                return 1;
            }
        } else if (arg == "--geometric-restarts") {
            geometric_restarts = true;
        } else if (arg == "--no-geometric-restarts") {
            geometric_restarts = false;
        } else if (arg == "--incumbent-guided-restarts") {
            incumbent_guided_restarts = true;
        } else if (arg == "--no-incumbent-guided-restarts") {
            incumbent_guided_restarts = false;
        } else if (arg == "--restart-branch-diversification") {
            restart_branch_diversification = true;
        } else if (arg == "--no-restart-branch-diversification") {
            restart_branch_diversification = false;
        } else if (arg == "--restart-overhead-allowance" || arg == "--root-learning-allowance") {
            if (i + 2 >= argc) {
                std::fprintf(stderr, "%s requires a fraction in [0, 1] and a work limit\n",
                             argv[i]);
                return 1;
            }
            const char* fraction_text = argv[++i];
            char* fraction_end = nullptr;
            const double fraction = std::strtod(fraction_text, &fraction_end);
            const std::string_view work_text = argv[++i];
            std::uint64_t work_limit = 0;
            const char* end = work_text.data() + work_text.size();
            const auto [parsed, ec] = std::from_chars(work_text.data(), end, work_limit);
            if (fraction_end == fraction_text || *fraction_end != '\0' ||
                !std::isfinite(fraction) || fraction < 0.0 || fraction > 1.0 || ec != std::errc{} ||
                parsed != end) {
                std::fprintf(stderr,
                             "%s requires a fraction in [0, 1] and an unsigned work limit\n",
                             argv[i - 2]);
                return 1;
            }
            auto& allowance = arg == "--restart-overhead-allowance" ? restart_overhead_allowance
                                                                    : root_learning_allowance;
            allowance = mipx::MipOverheadLimit{fraction, work_limit};
        } else if (arg == "--bound-conflict-learning") {
            bound_conflict_learning = true;
        } else if (arg == "--no-bound-conflict-learning") {
            bound_conflict_learning = false;
        } else if (arg == "--reconvergence-cuts") {
            reconvergence_cuts = true;
        } else if (arg == "--no-reconvergence-cuts") {
            reconvergence_cuts = false;
        } else if (arg == "--conflict-ray-shortening") {
            conflict_ray_shortening = true;
        } else if (arg == "--no-conflict-ray-shortening") {
            conflict_ray_shortening = false;
        } else if (arg == "--conflict-lp-proofs") {
            conflict_lp_proofs = true;
        } else if (arg == "--no-conflict-lp-proofs") {
            conflict_lp_proofs = false;
        } else if (arg == "--lp-objective-cutoff") {
            lp_objective_cutoff = true;
        } else if (arg == "--no-lp-objective-cutoff") {
            lp_objective_cutoff = false;
        } else if (arg == "--print-conflict-bench-stats") {
            print_conflict_bench_stats = true;
        } else if (arg == "--print-rapid-learning-bench-stats") {
            print_rapid_learning_bench_stats = true;
        } else if (arg == "--log-incumbents") {
            log_incumbents = true;
        } else if (arg == "--pre-lp-propagation") {
            pre_lp_propagation = true;
        } else if (arg == "--no-pre-lp-propagation") {
            pre_lp_propagation = false;
        } else if (arg == "--pre-lp-propagation-bounds") {
            pre_lp_propagation_bounds = true;
        } else if (arg == "--no-pre-lp-propagation-bounds") {
            pre_lp_propagation_bounds = false;
        } else if (arg == "--tree-presolve") {
            tree_presolve_enabled = true;
        } else if (arg == "--no-tree-presolve") {
            tree_presolve_enabled = false;
        } else if (arg == "--deterministic-tree-presolve") {
            deterministic_tree_presolve = true;
        } else if (arg == "--parallel-conflicts") {
            parallel_conflicts = true;
        } else if (arg == "--parallel-tree-cuts") {
            parallel_tree_cuts = true;
        } else if (arg == "--parallel-root-cuts") {
            parallel_root_cuts = true;
        } else if (arg == "--parallel-strong-branching") {
            parallel_strong_branching = true;
        } else if (arg == "--portfolio-arms" && i + 1 < argc) {
            portfolio_arms = std::max<mipx::Int>(0, static_cast<mipx::Int>(std::atoll(argv[++i])));
        } else if (arg == "--concurrent-root-heuristics") {
            concurrent_root_heuristics = true;
        } else if (arg == "--tree-presolve-auto") {
            tree_presolve_auto = true;
        } else if (arg == "--no-tree-presolve-auto") {
            tree_presolve_auto = false;
        } else if (arg == "--tree-presolve-max-depth" && i + 1 < argc) {
            tree_presolve_max_depth =
                std::max<mipx::Int>(1, static_cast<mipx::Int>(std::atoll(argv[++i])));
        } else if (arg == "--tree-presolve-min-frac" && i + 1 < argc) {
            tree_presolve_min_frac =
                std::max<mipx::Int>(1, static_cast<mipx::Int>(std::atoll(argv[++i])));
        } else if (arg == "--tree-presolve-depth-frequency" && i + 1 < argc) {
            tree_presolve_depth_frequency =
                std::max<mipx::Int>(1, static_cast<mipx::Int>(std::atoll(argv[++i])));
        } else if (arg == "--tree-cuts") {
            tree_cuts_enabled = true;
        } else if (arg == "--tree-cut-propagation") {
            tree_cut_propagation = true;
        } else if (arg == "--help" || arg == "-h") {
            printUsage(stdout);
            return 0;
        } else if (arg == "--cutoff-probing") {
            cutoff_probing = true;
        } else if (arg == "--no-cutoff-probing") {
            cutoff_probing = false;
        } else if (arg == "--cutoff-probing-work" && i + 1 < argc) {
            cutoff_probing_work = std::strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--root-restart") {
            root_restart = true;
        } else if (arg == "--no-root-restart") {
            root_restart = false;
        } else if (arg == "--early-root-restart") {
            early_root_restart = true;
        } else if (arg == "--root-fixing-after-heuristics") {
            root_fixing_after_heuristics = true;
        } else if (arg == "--restart-cuts") {
            restart_cuts = true;
        } else if (arg == "--no-restart-cuts") {
            restart_cuts = false;
        } else if (arg == "--root-cut-cost-perturbation") {
            root_cut_cost_perturbation = true;
        } else if (arg == "--no-root-cut-cost-perturbation") {
            root_cut_cost_perturbation = false;
        } else if (arg == "--root-cut-stall-cost-perturbation") {
            root_cut_stall_cost_perturbation = true;
        } else if (arg == "--no-root-cut-stall-cost-perturbation") {
            root_cut_stall_cost_perturbation = false;
        } else if (arg == "--root-cut-removal") {
            root_cut_removal = true;
        } else if (arg == "--no-root-cut-removal") {
            root_cut_removal = false;
        } else if (arg == "--node-cuts") {
            node_cuts = true;
        } else if (arg == "--no-node-cuts") {
            node_cuts = false;
        } else if (arg == "--node-tableau-cuts") {
            node_tableau_cuts = true;
        } else if (arg == "--no-node-tableau-cuts") {
            node_tableau_cuts = false;
        } else if (arg == "--probing") {
            probing_enabled = true;
        } else if (arg == "--no-probing") {
            probing_enabled = false;
        } else if (arg == "--probing-rounds" && i + 1 < argc) {
            probing_rounds = static_cast<mipx::Int>(std::atoll(argv[++i]));
        } else if (arg == "--probing-probes" && i + 1 < argc) {
            probing_probes = static_cast<mipx::Int>(std::atoll(argv[++i]));
        } else if (arg == "--probing-time" && i + 1 < argc) {
            probing_time = std::atof(argv[++i]);
        } else if (arg == "--probing-work" && i + 1 < argc) {
            probing_work =
                static_cast<std::uint64_t>(std::max<long long>(0, std::atoll(argv[++i])));
        } else if (arg == "--probing-implications") {
            probing_implications = true;
        } else if (arg == "--no-probing-implications") {
            probing_implications = false;
        } else if (arg == "--probing-vubs") {
            probing_vubs = true;
        } else if (arg == "--no-probing-vubs") {
            probing_vubs = false;
        } else if (arg == "--systematic-probing") {
            systematic_probing = true;
        } else if (arg == "--no-systematic-probing") {
            systematic_probing = false;
        } else if ((arg == "--systematic-probing-pairs" || arg == "--systematic-probing-rows") &&
                   i + 1 < argc) {
            const std::string_view value = argv[++i];
            const auto end = value.data() + value.size();
            mipx::Int count = 0;
            const auto [parsed, ec] = std::from_chars(value.data(), end, count);
            if (ec != std::errc{} || parsed != end || count <= 0) {
                std::fprintf(stderr, "%s requires a positive integer\n", arg.c_str());
                return 1;
            }
            (arg == "--systematic-probing-pairs" ? systematic_probing_pairs
                                                 : systematic_probing_rows) = count;
        } else if (arg == "--root-rapid-learning") {
            root_rapid_learning = true;
        } else if (arg == "--no-root-rapid-learning") {
            root_rapid_learning = false;
        } else if (arg == "--root-lp-lookahead") {
            root_lp_lookahead = true;
        } else if (arg == "--no-root-lp-lookahead") {
            root_lp_lookahead = false;
        } else if ((arg == "--root-rapid-learning-nodes" || arg == "--root-rapid-learning-rows" ||
                    arg == "--root-lp-lookahead-depth" || arg == "--root-lp-lookahead-work" ||
                    arg == "--tree-branch-lookahead-probes") &&
                   i + 1 < argc) {
            const std::string_view value = argv[++i];
            const auto end = value.data() + value.size();
            mipx::Int count = 0;
            const auto [parsed, ec] = std::from_chars(value.data(), end, count);
            if (ec != std::errc{} || parsed != end || count < 0) {
                std::fprintf(stderr, "%s requires a nonnegative integer\n", arg.c_str());
                return 1;
            }
            if (arg == "--root-lp-lookahead-depth") {
                if (count != 2 && count != 3) {
                    std::fprintf(stderr, "%s requires 2 or 3\n", arg.c_str());
                    return 1;
                }
                root_lp_lookahead_depth = count;
            } else if (arg == "--root-lp-lookahead-work") {
                root_lp_lookahead_work = count;
            } else if (arg == "--tree-branch-lookahead-probes") {
                tree_branch_lookahead_probes = count;
            } else {
                (arg == "--root-rapid-learning-nodes" ? rapid_learning_nodes
                                                      : rapid_learning_rows) = count;
            }
        } else if (arg == "--presolve-probing-time" && i + 1 < argc) {
            presolve_probing_time = std::max(0.0, std::atof(argv[++i]));
        } else if (arg == "--clique-table") {
            clique_table_enabled = true;
        } else if (arg == "--no-clique-table") {
            clique_table_enabled = false;
        } else if (arg == "--clique-max-binaries" && i + 1 < argc) {
            clique_max_binaries = static_cast<mipx::Int>(std::clamp<long long>(
                std::atoll(argv[++i]), 0, std::numeric_limits<mipx::Int>::max()));
        } else if (arg == "--plunge-depth" && i + 1 < argc) {
            plunge_depth = static_cast<mipx::Int>(std::atoll(argv[++i]));
        } else if (arg == "--no-plunge") {
            plunge_depth = 0;
        } else if (arg == "--incumbent-dive" && i + 1 < argc) {
            incumbent_dive = static_cast<mipx::Int>(std::atoll(argv[++i]));
        } else if (arg == "--no-incumbent-dive") {
            incumbent_dive = 0;
        } else if (arg == "--plunge-bound-quotient" && i + 1 < argc) {
            plunge_bound_quotient = std::atof(argv[++i]);
        } else if (arg == "--plunge-gap-quotient" && i + 1 < argc) {
            plunge_gap_quotient = std::atof(argv[++i]);
        } else if (arg == "--best-bound-interval" && i + 1 < argc) {
            best_bound_interval = static_cast<mipx::Int>(std::atoll(argv[++i]));
        } else if (arg == "--no-tree-cuts") {
            tree_cuts_enabled = false;
        } else if (arg == "--objective-propagation") {
            objective_propagation = true;
        } else if (arg == "--no-objective-propagation") {
            objective_propagation = false;
        } else if (arg == "--objective-integrality") {
            objective_integrality = true;
        } else if (arg == "--no-objective-integrality") {
            objective_integrality = false;
        } else if (arg == "--tree-pseudocosts") {
            tree_pseudocosts = true;
        } else if (arg == "--no-tree-pseudocosts") {
            tree_pseudocosts = false;
        } else if (arg == "--balanced-branch-score") {
            branch_score_mode = mipx::BranchScoreMode::Balanced;
        } else if (arg == "--no-balanced-branch-score") {
            branch_score_mode = mipx::BranchScoreMode::LargerGain;
        } else if (arg == "--branch-score" && i + 1 < argc) {
            const std::string_view mode = argv[++i];
            if (mode == "max") {
                branch_score_mode = mipx::BranchScoreMode::LargerGain;
            } else if (mode == "balanced") {
                branch_score_mode = mipx::BranchScoreMode::Balanced;
            } else if (mode == "product") {
                branch_score_mode = mipx::BranchScoreMode::Product;
            } else if (mode == "hybrid") {
                branch_score_mode = mipx::BranchScoreMode::Hybrid;
            } else {
                std::fprintf(stderr, "--branch-score requires max, balanced, product, or hybrid\n");
                return 1;
            }
        } else if (arg == "--strong-branch-lp-budget") {
            strong_branch_lp_budget = true;
        } else if (arg == "--no-strong-branch-lp-budget") {
            strong_branch_lp_budget = false;
        } else if (arg == "--probe-until-best-reliable") {
            probe_until_best_reliable = true;
        } else if (arg == "--no-probe-until-best-reliable") {
            probe_until_best_reliable = false;
        } else if (arg == "--probe-every-unreliable") {
            probe_every_unreliable = true;
        } else if (arg == "--no-probe-every-unreliable") {
            probe_every_unreliable = false;
        } else if (arg == "--strong-branch-reliability" && i + 1 < argc) {
            strong_branch_reliability = std::atoi(argv[++i]);
            if (*strong_branch_reliability < 1) {
                std::fprintf(stderr, "Error: --strong-branch-reliability must be at least 1\n");
                return 1;
            }
        } else if (arg == "--tighten-refuted-sides") {
            tighten_refuted_sides = true;
        } else if (arg == "--no-tighten-refuted-sides") {
            tighten_refuted_sides = false;
        } else if (arg == "--inherit-bounds") {
            inherit_bounds = true;
        } else if (arg == "--no-inherit-bounds") {
            inherit_bounds = false;
        } else if (arg == "--probe-start" && i + 1 < argc) {
            const std::string_view start = argv[++i];
            if (start == "basis") {
                probe_start = mipx::ProbeStart::Basis;
            } else if (start == "factors") {
                probe_start = mipx::ProbeStart::Factors;
            } else if (start == "factors-and-weights") {
                probe_start = mipx::ProbeStart::FactorsAndWeights;
            } else {
                std::fprintf(stderr,
                             "--probe-start requires basis, factors, or factors-and-weights\n");
                return 1;
            }
        } else if (arg == "--directional-inference") {
            directional_inference = true;
        } else if (arg == "--branch-subtree-history") {
            branch_subtree_history = true;
        } else if (arg == "--inference-branch-coverage") {
            inference_branch_coverage = true;
        } else if (arg == "--inference-branch-score") {
            inference_branch_score = true;
        } else if (arg == "--branch-cutoff-stats") {
            branch_cutoff_stats = true;
        } else if (arg == "--branch-dual-degeneracy") {
            branch_dual_degeneracy = true;
        } else if (arg == "--branch-cutoff-score" && i + 1 < argc) {
            const std::string_view mode = argv[++i];
            if (mode == "off") {
                branch_cutoff_score = mipx::BranchCutoffScoreMode::Off;
            } else if (mode == "record") {
                branch_cutoff_score = mipx::BranchCutoffScoreMode::RecordOnly;
            } else if (mode == "on") {
                branch_cutoff_score = mipx::BranchCutoffScoreMode::Score;
            } else {
                std::fprintf(stderr, "--branch-cutoff-score requires off, record, or on\n");
                return 2;
            }
        } else if (arg == "--serial-node-policy" && i + 1 < argc) {
            serial_node_policy_name = argv[++i];
            const std::string_view policy = serial_node_policy_name;
            if (policy == "best-first") {
                serial_node_policy = mipx::NodePolicy::BestFirst;
            } else if (policy == "best-estimate") {
                serial_node_policy = mipx::NodePolicy::BestEstimate;
            } else if (policy == "depth-biased") {
                serial_node_policy = mipx::NodePolicy::DepthBiased;
            } else if (policy == "hybrid-estimate") {
                serial_node_policy = mipx::NodePolicy::HybridEstimate;
            } else {
                std::fprintf(stderr, "Invalid serial node policy: %s\n", serial_node_policy_name);
                return 2;
            }
        } else if (arg == "--cut-strengthening") {
            cut_strengthening = true;
        } else if (arg == "--no-cut-strengthening") {
            cut_strengthening = false;
        } else if (arg == "--root-cut-recheck") {
            root_cut_recheck = true;
        } else if (arg == "--no-root-cut-recheck") {
            root_cut_recheck = false;
        } else if (arg == "--root-cut-orthogonal-selection") {
            root_cut_orthogonal_selection = true;
        } else if (arg == "--no-root-cut-orthogonal-selection") {
            root_cut_orthogonal_selection = false;
        } else if (arg == "--root-cut-retry-backoff") {
            root_cut_retry_backoff = true;
        } else if (arg == "--no-root-cut-retry-backoff") {
            root_cut_retry_backoff = false;
        } else if (arg == "--cut-effort" && i + 1 < argc) {
            const std::string_view mode = argv[++i];
            if (mode == "conservative") {
                cut_effort = mipx::CutEffortMode::Conservative;
            } else if (mode == "auto") {
                cut_effort = mipx::CutEffortMode::Auto;
            } else if (mode == "aggressive") {
                cut_effort = mipx::CutEffortMode::Aggressive;
            } else {
                std::fprintf(stderr, "--cut-effort requires conservative, auto, or aggressive\n");
                return 1;
            }
        } else if ((arg == "--root-cut-rounds" || arg == "--root-cuts-per-round" ||
                    arg == "--root-cuts-per-family") &&
                   i + 1 < argc) {
            std::optional<mipx::Int>& limit = arg == "--root-cut-rounds" ? root_cut_rounds
                                              : arg == "--root-cuts-per-round"
                                                  ? root_cuts_per_round
                                                  : root_cuts_per_family;
            const std::string_view value = argv[++i];
            const auto end = value.data() + value.size();
            mipx::Int parsed_limit = -1;
            const auto [parsed, ec] = std::from_chars(value.data(), end, parsed_limit);
            if (ec != std::errc{} || parsed != end || parsed_limit < 0) {
                std::fprintf(stderr, "%s requires a nonnegative integer\n", argv[i - 1]);
                return 1;
            }
            limit = parsed_limit;
        } else if (arg == "--root-cut-time-share" && i + 1 < argc) {
            const std::string_view value = argv[++i];
            const auto end = value.data() + value.size();
            double share = -1.0;
            const auto [parsed, ec] = std::from_chars(value.data(), end, share);
            if (ec != std::errc{} || parsed != end || !(share >= 0.0 && share <= 1.0)) {
                std::fprintf(stderr, "--root-cut-time-share requires a number in [0, 1]\n");
                return 1;
            }
            root_cut_time_share = share;
        } else if (arg == "--root-cut-propagation") {
            root_cut_propagation = true;
        } else if (arg == "--root-cut-inference") {
            root_cut_inference = true;
        } else if (arg == "--root-inactive-cut-propagation") {
            root_inactive_cut_propagation = true;
        } else if (arg == "--root-cutoff-feedback") {
            root_cutoff_feedback = true;
        } else if (arg == "--propagation-scheduler") {
            propagation_scheduler = true;
        } else if (arg == "--root-cut-propagation-row-budget" && i + 1 < argc) {
            const std::string_view value = argv[++i];
            const auto end = value.data() + value.size();
            const auto [parsed, ec] =
                std::from_chars(value.data(), end, root_cut_propagation_row_budget);
            if (ec != std::errc{} || parsed != end || root_cut_propagation_row_budget < 0) {
                std::fprintf(stderr,
                             "--root-cut-propagation-row-budget requires a nonnegative integer\n");
                return 1;
            }
        } else if (arg == "--root-flow-cover") {
            root_flow_cover = true;
        } else if (arg == "--root-aggregate-cuts") {
            root_aggregate_cuts = true;
        } else if (arg == "--cmir-delta-search") {
            cmir_delta_search = true;
        } else if (arg == "--implbd-probing") {
            implbd_probing = true;
        } else if (arg == "--modk-aggregation") {
            modk_aggregation = true;
        } else if (arg == "--path-cuts") {
            path_cuts = true;
        } else if (arg == "--no-path-cuts") {
            path_cuts = false;
        } else if (arg == "--tableau-cuts") {
            tableau_cuts = true;
        } else if (arg == "--no-tableau-cuts") {
            tableau_cuts = false;
        } else if (arg == "--row-variable-bounds") {
            row_variable_bounds = true;
        } else if (arg == "--no-row-variable-bounds") {
            row_variable_bounds = false;
        } else if (arg == "--clique-search") {
            clique_search = true;
        } else if (arg == "--no-clique-search") {
            clique_search = false;
        } else if (arg == "--cutgen-covers") {
            cutgen_covers = true;
        } else if (arg == "--sos1-native-branching") {
            sos1_native_branching = true;
        } else if (arg == "--sos2-adjacent-intervals") {
            sos2_adjacent_intervals = true;
        } else if (arg == "--sos2-native-branching") {
            sos2_native_branching = true;
        } else if (arg == "--sos2-propagation") {
            sos2_propagation = true;
        } else if (parsePresolveRuleFlag(arg, presolve_rules)) {
            // Parsed into presolve_rules.
        } else if (arg == "--verbose") {
            verbose = true;
        } else if (arg == "--quiet") {
            verbose = false;
        } else if (arg == "--print-backend") {
            print_backend = true;
        } else if (arg == "--write-solution" && i + 1 < argc) {
            solution_file = argv[++i];
        } else if (arg == "--print-det-heur-gate") {
            print_det_heur_gate = true;
        } else if (arg == "--barrier") {
            lp_mode = LpMode::Barrier;
        } else if (arg == "--pdlp") {
            lp_mode = LpMode::Pdlp;
        } else if (arg == "--dual") {
            lp_mode = LpMode::Dual;
        } else if (arg == "--concurrent-root") {
            lp_mode = LpMode::Concurrent;
        } else if (arg == "--parallel-mode" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode == "deterministic") {
                parallel_mode = mipx::ParallelMode::Deterministic;
            } else if (mode == "opportunistic") {
                parallel_mode = mipx::ParallelMode::Opportunistic;
            } else {
                std::fprintf(stderr,
                             "Invalid --parallel-mode value: %s "
                             "(expected deterministic or opportunistic)\n",
                             mode.c_str());
                return 1;
            }
        } else if (arg == "--heur-deterministic") {
            parallel_mode = mipx::ParallelMode::Deterministic;
        } else if (arg == "--heur-opportunistic") {
            parallel_mode = mipx::ParallelMode::Opportunistic;
        } else if (arg == "--persistent-tree-workers") {
            persistent_tree_workers = true;
        } else if (arg == "--deterministic-batch-branching") {
            deterministic_batch_branching = true;
        } else if (arg == "--no-deterministic-batch-branching") {
            deterministic_batch_branching = false;
        } else if (arg == "--seed" && i + 1 < argc) {
            heuristic_seed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--root-heur-max-int-inf" && i + 1 < argc) {
            root_heur_max_int_inf =
                std::max<mipx::Int>(1, static_cast<mipx::Int>(std::atoll(argv[++i])));
        } else if (arg == "--root-heur-max-int-vars" && i + 1 < argc) {
            root_heur_max_int_vars =
                std::max<mipx::Int>(1, static_cast<mipx::Int>(std::atoll(argv[++i])));
        } else if (arg == "--root-feasjump-restarts" && i + 1 < argc) {
            const std::string_view value = argv[++i];
            mipx::Int restarts = 0;
            const auto end = value.data() + value.size();
            const auto [parsed, ec] = std::from_chars(value.data(), end, restarts);
            if (ec != std::errc{} || parsed != end || restarts < 0 ||
                restarts > mipx::HeuristicRuntimeConfig::kDefaultRootFeasibilityJumpRestarts) {
                std::fprintf(stderr, "--root-feasjump-restarts requires an integer from 0 to %d\n",
                             mipx::HeuristicRuntimeConfig::kDefaultRootFeasibilityJumpRestarts);
                return 1;
            }
            root_feasjump_restarts = restarts;
        } else if (arg == "--root-lp-rounding-iterations" && i + 1 < argc) {
            const std::string_view value = argv[++i];
            mipx::Int iterations = 0;
            const auto end = value.data() + value.size();
            const auto [parsed, ec] = std::from_chars(value.data(), end, iterations);
            if (ec != std::errc{} || parsed != end || iterations < 0) {
                std::fprintf(stderr,
                             "--root-lp-rounding-iterations requires a non-negative integer\n");
                return 1;
            }
            root_lp_rounding_iterations = iterations;
        } else if (arg == "--pre-root-fj") {
            pre_root_fj = true;
        } else if (arg == "--no-pre-root-fj") {
            pre_root_fj = false;
        } else if (arg == "--pre-root-fj-fresh-retries" && i + 1 < argc) {
            const std::string_view value = argv[++i];
            mipx::Int retries = 0;
            const auto end = value.data() + value.size();
            const auto [parsed, ec] = std::from_chars(value.data(), end, retries);
            if (ec != std::errc{} || parsed != end || retries < 0) {
                std::fprintf(stderr,
                             "--pre-root-fj-fresh-retries requires a non-negative integer\n");
                return 1;
            }
            pre_root_fj_fresh_retries = retries;
        } else if (arg == "--pre-root-fj-fresh-work" && i + 1 < argc) {
            const std::string_view value = argv[++i];
            mipx::Int work = 0;
            const auto end = value.data() + value.size();
            const auto [parsed, ec] = std::from_chars(value.data(), end, work);
            if (ec != std::errc{} || parsed != end || work < 1) {
                std::fprintf(stderr, "--pre-root-fj-fresh-work requires a positive integer\n");
                return 1;
            }
            pre_root_fj_fresh_work = work;
        } else if (arg == "--pre-root-fj-objective-work" && i + 1 < argc) {
            const std::string_view value = argv[++i];
            mipx::Int work = 0;
            const auto end = value.data() + value.size();
            const auto [parsed, ec] = std::from_chars(value.data(), end, work);
            if (ec != std::errc{} || parsed != end || work < 0) {
                std::fprintf(stderr,
                             "--pre-root-fj-objective-work requires a non-negative integer\n");
                return 1;
            }
            pre_root_fj_objective_work = work;
        } else if (arg == "--loaded-fj") {
            loaded_fj = true;
        } else if (arg == "--no-loaded-fj") {
            loaded_fj = false;
        } else if (arg == "--root-submip") {
            root_submip = true;
        } else if (arg == "--no-root-submip") {
            root_submip = false;
        } else if (arg == "--submip-rins") {
            submip_rins = true;
        } else if (arg == "--no-submip-rins") {
            submip_rins = false;
        } else if (arg == "--submip-rins-own-allowance") {
            submip_rins_own_allowance = true;
        } else if (arg == "--no-submip-rins-own-allowance") {
            submip_rins_own_allowance = false;
        } else if (arg == "--submip-rins-iteration-limit") {
            submip_rins_iteration_limit = true;
        } else if (arg == "--no-submip-rins-iteration-limit") {
            submip_rins_iteration_limit = false;
        } else if (arg == "--submip-stall-nodes" && i + 1 < argc) {
            const std::string_view value = argv[++i];
            mipx::Int nodes = 0;
            const auto end = value.data() + value.size();
            const auto [parsed, ec] = std::from_chars(value.data(), end, nodes);
            if (ec != std::errc{} || parsed != end || nodes < 0) {
                std::fprintf(stderr, "--submip-stall-nodes requires a non-negative integer\n");
                return 1;
            }
            submip_stall_nodes = nodes;
        } else if (arg == "--submip-plunge-depth" && i + 1 < argc) {
            const std::string_view value = argv[++i];
            mipx::Int depth = 0;
            const auto end = value.data() + value.size();
            const auto [parsed, ec] = std::from_chars(value.data(), end, depth);
            if (ec != std::errc{} || parsed != end || depth < 0) {
                std::fprintf(stderr, "--submip-plunge-depth requires a non-negative integer\n");
                return 1;
            }
            submip_plunge_depth = depth;
        } else if (arg == "--nested-submip-cut-rounds" && i + 1 < argc) {
            const std::string_view value = argv[++i];
            mipx::Int rounds = 0;
            const auto end = value.data() + value.size();
            const auto [parsed, ec] = std::from_chars(value.data(), end, rounds);
            if (ec != std::errc{} || parsed != end || rounds < 0) {
                std::fprintf(stderr,
                             "--nested-submip-cut-rounds requires a non-negative integer\n");
                return 1;
            }
            nested_submip_cut_rounds = rounds;
        } else if (arg == "--submip-rens") {
            submip_rens = true;
        } else if (arg == "--no-submip-rens") {
            submip_rens = false;
        } else if (arg == "--pre-root-lpfree") {
            pre_root_lpfree = true;
        } else if (arg == "--no-pre-root-lpfree") {
            pre_root_lpfree = false;
        } else if (arg == "--pre-root-work" && i + 1 < argc) {
            pre_root_work = std::max(1.0, std::atof(argv[++i]));
        } else if (arg == "--pre-root-rounds" && i + 1 < argc) {
            pre_root_rounds = std::max<mipx::Int>(1, static_cast<mipx::Int>(std::atoll(argv[++i])));
        } else if (arg == "--pre-root-no-early-stop") {
            pre_root_early_stop = false;
        } else if (arg == "--pre-root-lplight") {
            pre_root_lplight = true;
        } else if (arg == "--no-pre-root-lplight") {
            pre_root_lplight = false;
        } else if (arg == "--pre-root-portfolio") {
            pre_root_portfolio = true;
        } else if (arg == "--pre-root-fixed") {
            pre_root_portfolio = false;
        } else if (arg == "--no-symmetry") {
            symmetry_enabled = false;
        } else if (arg == "--exact-refine-off") {
            exact_refine_mode = mipx::ExactRefinementMode::Off;
        } else if (arg == "--exact-refine-auto") {
            exact_refine_mode = mipx::ExactRefinementMode::Auto;
        } else if (arg == "--exact-refine-on") {
            exact_refine_mode = mipx::ExactRefinementMode::On;
        } else if (arg == "--exact-rational-check") {
            exact_rational_check = true;
        } else if (arg == "--exact-no-rational-check") {
            exact_rational_check = false;
        } else if (arg == "--exact-warning-tol" && i + 1 < argc) {
            exact_warning_tol = std::max(1e-12, std::atof(argv[++i]));
        } else if (arg == "--exact-cert-tol" && i + 1 < argc) {
            exact_cert_tol = std::max(1e-12, std::atof(argv[++i]));
        } else if (arg == "--exact-max-rounds" && i + 1 < argc) {
            exact_max_rounds =
                std::max<mipx::Int>(1, static_cast<mipx::Int>(std::atoll(argv[++i])));
        } else if (arg == "--exact-repair-passes" && i + 1 < argc) {
            exact_repair_passes =
                std::max<mipx::Int>(1, static_cast<mipx::Int>(std::atoll(argv[++i])));
        } else if (arg == "--exact-rational-scale" && i + 1 < argc) {
            exact_rational_scale = std::max(1.0, std::atof(argv[++i]));
        } else if (arg == "--dual-idiot-crash") {
            dual_idiot_crash = true;
        } else if (arg == "--dual-no-idiot-crash") {
            dual_idiot_crash = false;
        } else if (arg == "--dual-triangular-crash" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode == "off") {
                dual_triangular_crash = mipx::TriangularCrash::Off;
            } else if (mode == "gub") {
                dual_triangular_crash = mipx::TriangularCrash::Gub;
            } else if (mode == "network") {
                dual_triangular_crash = mipx::TriangularCrash::Network;
            } else {
                std::fprintf(stderr, "Unknown triangular crash: %s\n", mode.c_str());
                return 1;
            }
        } else if (arg == "--dual-primal-devex") {
            dual_primal_devex_override = 1;
        } else if (arg == "--dual-no-primal-devex") {
            dual_primal_devex_override = 0;
        } else if (arg == "--dual-box-phase1") {
            dual_box_phase1 = true;
        } else if (arg == "--dual-no-box-phase1") {
            dual_box_phase1 = false;
        } else if (arg == "--dual-highs-devex-update") {
            dual_highs_devex_update = true;
        } else if (arg == "--dual-highs-devex-framework") {
            dual_highs_devex_framework = true;
        } else if (arg == "--dual-box-perturbation-scale" && i + 1 < argc) {
            dual_box_perturbation_scale = std::atof(argv[++i]);
        } else if (arg == "--dual-scaling" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode == "auto") {
                dual_scaling = mipx::ScalingStrategy::Auto;
            } else if (mode == "equilibration") {
                dual_scaling = mipx::ScalingStrategy::Equilibration;
            } else if (mode == "geomean") {
                dual_scaling = mipx::ScalingStrategy::GeometricMean;
            } else if (mode == "ruiz") {
                dual_scaling = mipx::ScalingStrategy::Ruiz;
            } else if (mode == "pow2") {
                dual_scaling = mipx::ScalingStrategy::Pow2Equilibration;
            } else {
                std::fprintf(stderr,
                             "Invalid --dual-scaling value: %s "
                             "(expected auto, equilibration, geomean, ruiz or pow2)\n",
                             mode.c_str());
                return 1;
            }
        } else if (arg == "--dual-pricing" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode == "auto") {
                dual_pricing = mipx::PricingStrategy::Auto;
            } else if (mode == "dse") {
                dual_pricing = mipx::PricingStrategy::SteepestEdge;
            } else if (mode == "devex") {
                dual_pricing = mipx::PricingStrategy::Devex;
            } else {
                std::fprintf(stderr,
                             "Invalid --dual-pricing value: %s (expected auto, dse or devex)\n",
                             mode.c_str());
                return 1;
            }
        } else if (arg == "--dual-dse-fallback" && i + 1 < argc) {
            const std::string rule = argv[++i];
            if (rule == "cost") {
                dual_dse_fallback = mipx::DseFallbackRule::Cost;
            } else if (rule == "highs") {
                dual_dse_fallback = mipx::DseFallbackRule::HiGHS;
            } else {
                std::fprintf(stderr,
                             "Invalid --dual-dse-fallback value: %s (expected cost or highs)\n",
                             rule.c_str());
                return 1;
            }
        } else if (arg == "--dual-bfrt") {
            dual_bfrt = 1;
        } else if (arg == "--dual-no-bfrt") {
            dual_bfrt = 0;
        } else if (arg == "--dual-bfrt-wide-only") {
            dual_bfrt = 2;
        } else if (arg == "--dual-adaptive-bfrt") {
            dual_adaptive_bfrt = true;
        } else if (arg == "--dual-no-adaptive-bfrt") {
            dual_adaptive_bfrt = false;
        } else if (arg == "--dual-sparse-flip-update") {
            dual_sparse_flip_update = true;
        } else if (arg == "--dual-no-sparse-flip-update") {
            dual_sparse_flip_update = false;
        } else if (arg == "--dual-lu-update-limit" && i + 1 < argc) {
            dual_lu_update_limit = static_cast<mipx::Int>(std::atoll(argv[++i]));
        } else if (arg == "--dual-lu-update" && i + 1 < argc) {
            const std::string kind = argv[++i];
            if (kind == "pf") {
                dual_lu_forrest_tomlin = false;
            } else if (kind == "ft") {
                dual_lu_forrest_tomlin = true;
            } else {
                std::fprintf(stderr, "Invalid --dual-lu-update value: %s (expected pf or ft)\n",
                             kind.c_str());
                return 1;
            }
        } else if (arg == "--dual-lu-ft-drop-tol" && i + 1 < argc) {
            dual_lu_ft_drop_tolerance = std::atof(argv[++i]);
        } else if (arg == "--dual-lu-dense-switch" && i + 1 < argc) {
            dual_lu_dense_switch_density = std::atof(argv[++i]);
        } else if (arg == "--dual-lu-prepass" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode != "on" && mode != "off") {
                std::fprintf(stderr, "Invalid --dual-lu-prepass value: %s (expected on or off)\n",
                             mode.c_str());
                return 1;
            }
            dual_lu_singleton_prepass = mode == "on";
        } else if (arg == "--dual-lu-batched-buckets" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode != "on" && mode != "off") {
                std::fprintf(stderr,
                             "Invalid --dual-lu-batched-buckets value: %s (expected on or off)\n",
                             mode.c_str());
                return 1;
            }
            dual_lu_batched_bucket_moves = mode == "on";
        } else if (arg == "--dual-lu-fast-setup" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode != "on" && mode != "off") {
                std::fprintf(stderr,
                             "Invalid --dual-lu-fast-setup value: %s (expected on or off)\n",
                             mode.c_str());
                return 1;
            }
            dual_lu_fast_setup = mode == "on";
        } else if (arg == "--dual-lu-skip-empty-buckets" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode != "on" && mode != "off") {
                std::fprintf(
                    stderr, "Invalid --dual-lu-skip-empty-buckets value: %s (expected on or off)\n",
                    mode.c_str());
                return 1;
            }
            dual_lu_skip_empty_buckets = mode == "on";
        } else if (arg == "--dual-lu-threshold-search" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode != "on" && mode != "off") {
                std::fprintf(stderr,
                             "Invalid --dual-lu-threshold-search value: %s (expected on or off)\n",
                             mode.c_str());
                return 1;
            }
            dual_lu_threshold_pivot_search = mode == "on";
        } else if (arg == "--dual-lu-logical-first" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode != "on" && mode != "off") {
                std::fprintf(stderr,
                             "Invalid --dual-lu-logical-first value: %s (expected on or off)\n",
                             mode.c_str());
                return 1;
            }
            dual_lu_logical_first = mode == "on";
        } else if (arg == "--dual-lu-work-refactor" && i + 1 < argc) {
            dual_lu_work_refactor_ratio = std::atof(argv[++i]);
        } else if (arg == "--dual-dense-row-price") {
            dual_dense_row_price = true;
        } else if (arg == "--dual-row-price-actual-work") {
            dual_row_price_actual_work = true;
        } else if (arg == "--dual-row-price-nonbasic") {
            dual_row_price_nonbasic = true;
        } else if (arg == "--dual-no-row-price-nonbasic") {
            dual_row_price_nonbasic = false;
        } else if (arg == "--dual-retain-dse-weights") {
            dual_retain_dse_weights = true;
        } else if (arg == "--dual-no-retain-dse-weights") {
            dual_retain_dse_weights = false;
        } else if (arg == "--dual-devex-stall-switch" && i + 1 < argc) {
            const char* value = argv[++i];
            char* end = nullptr;
            const long pivots = std::strtol(value, &end, 10);
            if (end == value || *end != '\0' || pivots < -1 ||
                pivots > std::numeric_limits<mipx::Int>::max()) {
                std::fprintf(stderr,
                             "Invalid --dual-devex-stall-switch value: %s (expected -1 for the "
                             "default, 0 for off or a pivot count)\n",
                             value);
                return 1;
            }
            dual_devex_stall_switch = static_cast<mipx::Int>(pivots);
        } else if (arg == "--dual-dse-exact-pivot-weight") {
            dual_dse_exact_pivot_weight = true;
        } else if (arg == "--dual-no-dse-exact-pivot-weight") {
            dual_dse_exact_pivot_weight = false;
        } else if (arg == "--dual-final-dual-tol" && i + 1 < argc) {
            const char* value = argv[++i];
            char* end = nullptr;
            const double tol = std::strtod(value, &end);
            if (end == value || *end != '\0' || !(tol >= 0.0 && tol < 1e-7)) {
                std::fprintf(stderr,
                             "Invalid --dual-final-dual-tol value: %s (expected 0 for off or a "
                             "tolerance in (0, 1e-7))\n",
                             value);
                return 1;
            }
            dual_final_dual_tol = tol;
        } else if (arg == "--dual-final-primal-tol" && i + 1 < argc) {
            const char* value = argv[++i];
            char* end = nullptr;
            const double tol = std::strtod(value, &end);
            if (end == value || *end != '\0' || !(tol >= 0.0 && tol < 1e-7)) {
                std::fprintf(stderr,
                             "Invalid --dual-final-primal-tol value: %s (expected 0 for off or a "
                             "tolerance in (0, 1e-7))\n",
                             value);
                return 1;
            }
            dual_final_primal_tol = tol;
        } else if (arg == "--dual-chuzr-division-free") {
            dual_chuzr_division_free = true;
        } else if (arg == "--dual-option" && i + 1 < argc) {
            const std::string assignment = argv[++i];
            mipx::DualSimplexOptions check;
            if (auto set = mipx::setDualSimplexOption(check, assignment); !set) {
                std::fprintf(stderr, "%s\n", set.error().c_str());
                return 1;
            }
            dual_option_assignments.push_back(assignment);
        } else if (arg == "--dual-fused-update-passes") {
            dual_fused_update_passes = true;
        } else if (arg == "--dual-no-fused-update-passes") {
            dual_fused_update_passes = false;
        } else if (arg == "--dual-fused-chuzc") {
            dual_fused_chuzc = true;
        } else if (arg == "--dual-no-fused-chuzc") {
            dual_fused_chuzc = false;
        } else if (arg == "--legacy-lp-defaults") {
            // Read before the loop: flags beside it win, whatever the order.
        } else if (arg == "--lp-folding") {
            lp_folding = true;
        } else if (arg == "--no-lp-folding") {
            lp_folding = false;
            lp_folding_crossover = false;
        } else if (arg == "--lp-folding-crossover") {
            lp_folding = true;
            lp_folding_crossover = true;
        } else if (arg == "--lazy-rows") {
            lazy_rows = true;
        } else if (arg == "--sifting") {
            sifting = true;
        } else if ((arg == "--sifting-give-up-share" || arg == "--sifting-give-up-iters") &&
                   i + 1 < argc) {
            char* end = nullptr;
            const mipx::Real value = std::strtod(argv[++i], &end);
            if (end == argv[i] || *end != '\0' || !(value >= 0.0)) {
                std::fprintf(stderr, "Invalid %s value: %s (expected a number >= 0)\n", arg.c_str(),
                             argv[i]);
                return 1;
            }
            (arg == "--sifting-give-up-share" ? sifting_give_up_share : sifting_give_up_iters) =
                value;
        } else if (arg == "--sifting-trace") {
            sifting_trace = true;
        } else if (arg == "--dual-path-stats") {
            dual_path_stats = true;
        } else if (arg == "--dual-work-times") {
            dual_path_stats = true;
            dual_work_times = true;
        } else if (arg == "--search-stable") {
            search_profile = mipx::SearchProfile::Stable;
            search_profile_explicit = true;
        } else if (arg == "--search-default") {
            search_profile = mipx::SearchProfile::Default;
            search_profile_explicit = true;
        } else if (arg == "--search-aggressive") {
            search_profile = mipx::SearchProfile::Aggressive;
            search_profile_explicit = true;
        } else if (arg == "--pdlp-opt-norm" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode == "l2") {
                pdlp_options.optimality_norm = mipx::PdlpOptimalityNorm::L2;
            } else if (mode == "linf") {
                pdlp_options.optimality_norm = mipx::PdlpOptimalityNorm::LInf;
            } else {
                std::fprintf(stderr,
                             "Invalid --pdlp-opt-norm value: %s "
                             "(expected l2 or linf)\n",
                             mode.c_str());
                return 1;
            }
        } else if ((arg == "--pdlp-restart-gap-decay" || arg == "--pdlp-restart-kkt-decay") &&
                   i + 1 < argc) {
            const char* value = argv[++i];
            char* end = nullptr;
            const double fraction = std::strtod(value, &end);
            if (end == value || *end != '\0' || !(fraction >= 0.0 && fraction < 1.0)) {
                std::fprintf(stderr, "Invalid %s value: %s (expected a fraction in [0, 1))\n",
                             argv[i - 1], value);
                return 1;
            }
            if (arg == "--pdlp-restart-gap-decay")
                pdlp_options.restart_gap_decay = fraction;
            else
                pdlp_options.restart_kkt_decay = fraction;
        } else if (arg == "--pdlp-adaptive-eval-frequency") {
            pdlp_options.adaptive_eval_frequency = true;
        } else if (arg == "--pdlp-restart-first-step-anchor") {
            pdlp_options.restart_first_step_anchor = true;
        } else if (arg == "--gpu") {
            barrier_gpu = true;
        } else if (arg == "--no-gpu") {
            barrier_gpu = false;
        } else if (arg == "--gpu-min-rows" && i + 1 < argc) {
            barrier_gpu_min_rows =
                std::max<mipx::Int>(0, static_cast<mipx::Int>(std::atoll(argv[++i])));
        } else if (arg == "--gpu-min-nnz" && i + 1 < argc) {
            barrier_gpu_min_nnz =
                std::max<mipx::Int>(0, static_cast<mipx::Int>(std::atoll(argv[++i])));
        } else if (arg == "--barrier-ordering" && i + 1 < argc) {
            std::string mode = argv[++i];
            if (mode == "auto") {
                barrier_ordering = mipx::BarrierOrdering::Auto;
            } else if (mode == "amd") {
                barrier_ordering = mipx::BarrierOrdering::Amd;
            } else if (mode == "nd") {
                barrier_ordering = mipx::BarrierOrdering::Nd;
            } else if (mode == "cudss") {
                barrier_ordering = mipx::BarrierOrdering::CuDSS;
            } else if (mode == "screened") {
                barrier_ordering = mipx::BarrierOrdering::Screened;
            } else {
                std::fprintf(stderr, "Unknown barrier ordering: %s\n", mode.c_str());
                return 1;
            }
        } else if (arg == "--barrier-dualize" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode == "off") {
                barrier_dualize = mipx::BarrierDualize::Off;
            } else if (mode == "on") {
                barrier_dualize = mipx::BarrierDualize::On;
            } else if (mode == "auto") {
                barrier_dualize = mipx::BarrierDualize::Auto;
            } else {
                std::fprintf(stderr, "Unknown barrier dualization mode: %s\n", mode.c_str());
                return 1;
            }
        } else if (arg == "--barrier-ne" && i + 1 < argc) {
            // Normal-equations factor of the CPU barrier: the sparse
            // supernodal LL' of #290 (the CPU default, #295) or dense LL'.
            const std::string mode = argv[++i];
            if (mode == "dense") {
                barrier_ne = mipx::BarrierAlgorithm::CpuCholesky;
            } else if (mode == "sparse") {
                barrier_ne = mipx::BarrierAlgorithm::CpuSparseCholesky;
            } else {
                std::fprintf(stderr, "Unknown barrier normal-equations factor: %s\n", mode.c_str());
                return 1;
            }
        } else if (arg == "--barrier-augmented") {
            // The CPU augmented system with its sparse LDL' (#140), whatever
            // Auto would choose; it overrides --barrier-ne.
            barrier_augmented = true;
        } else if (arg == "--barrier-ne-lower-updates") {
            barrier_ne_lower_updates = true;
        } else if (arg == "--barrier-dense-cols" && i + 1 < argc) {
            // Most dense columns the sparse NE factor leaves out and solves by
            // Schur complement (#314); 0 keeps every column in the factor.
            barrier_dense_cols =
                std::max<mipx::Int>(0, static_cast<mipx::Int>(std::atoll(argv[++i])));
        } else if (arg == "--barrier-gpu-dense-cols" && i + 1 < argc) {
            barrier_gpu_dense_cols = static_cast<mipx::Int>(std::clamp<long long>(
                std::atoll(argv[++i]), 0, std::numeric_limits<mipx::Int>::max()));
        } else if (arg == "--barrier-implicit-bounds") {
            // Upper bounds inside the CPU IPM instead of as rows (#299).
            barrier_implicit_bounds = true;
        } else if (arg == "--barrier-crossover-pushes") {
            barrier_crossover_pushes = true;
        } else if (arg == "--barrier-gondzio" && i + 1 < argc) {
            // At most N Gondzio centrality correctors per CPU IPM iteration
            // (#293); 0 (the default) is off.
            barrier_gondzio =
                static_cast<mipx::Int>(std::clamp<long long>(std::atoll(argv[++i]), 0, 1000));
        } else if (arg == "--barrier-newton-refine" && i + 1 < argc) {
            // At most N refinement steps on the whole Newton system of each
            // CPU normal-equations solve (#740); 0 is off. Unset, the
            // backend's default: on for the sparse factor, off for the dense.
            barrier_newton_refine =
                static_cast<mipx::Int>(std::clamp<long long>(std::atoll(argv[++i]), 0, 100));
        } else if (arg == "--barrier-hsd") {
            // The CPU IPM on the homogeneous self-dual model (#370).
            barrier_hsd = true;
        } else if (arg == "--barrier-initial-point" && i + 1 < argc) {
            // Starting point of the CPU Mehrotra loop (#144).
            const std::string mode = argv[++i];
            if (mode == "auto") {
                barrier_initial_point = mipx::BarrierInitialPoint::Auto;
            } else if (mode == "mehrotra") {
                barrier_initial_point = mipx::BarrierInitialPoint::Mehrotra;
            } else if (mode == "hipo") {
                barrier_initial_point = mipx::BarrierInitialPoint::Hipo;
            } else {
                std::fprintf(stderr, "Unknown barrier initial point: %s\n", mode.c_str());
                return 1;
            }
        } else if (arg == "--format" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode == "auto") {
                model_format = mipx::ModelFormat::Auto;
            } else if (mode == "mps") {
                model_format = mipx::ModelFormat::Mps;
            } else if (mode == "lp") {
                model_format = mipx::ModelFormat::Lp;
            } else {
                std::fprintf(stderr,
                             "Invalid --format value: %s "
                             "(expected auto, mps or lp)\n",
                             mode.c_str());
                return 1;
            }
        } else if (arg == "--relax-integrality") {
            relax_integrality = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 1;
        }
    }

    if (probe_until_best_reliable && !strong_branch_lp_budget) {
        std::fprintf(stderr,
                     "Error: --probe-until-best-reliable needs --strong-branch-lp-budget\n");
        return 1;
    }
    if (probe_every_unreliable && !strong_branch_lp_budget) {
        std::fprintf(stderr, "Error: --probe-every-unreliable needs --strong-branch-lp-budget\n");
        return 1;
    }
    if (lazy_rows && sifting) {
        std::fprintf(stderr, "Error: --lazy-rows and --sifting cannot be combined\n");
        return 1;
    }
    if (!search_profile_explicit && num_threads > 1) {
        search_profile = mipx::SearchProfile::Aggressive;
    }
    // The solver ignores it there: re-adding removed cuts at nodes keeps node
    // bases valid only while one LP appends every global row (#766, #770).
    if (root_cut_removal.value_or(false) && num_threads > 1) {
        std::fprintf(stderr,
                     "Warning: --root-cut-removal applies to one thread only; "
                     "ignored with --threads %d\n",
                     num_threads);
    }
    if (node_tableau_cuts && !node_cuts) {
        std::fprintf(stderr, "Warning: --node-tableau-cuts is ignored without --node-cuts\n");
    }
    if (node_cuts && num_threads > 1) {
        std::fprintf(stderr,
                     "Warning: --node-cuts applies to one thread only; "
                     "ignored with --threads %d\n",
                     num_threads);
    }

    // Emptied before the solve, so a run that stops early (an exception, a
    // caller's timeout) leaves no earlier run's point behind, and a path that
    // cannot be written fails at once rather than after the solve.
    if (!solution_file.empty()) {
        // Emptying the model's own file would destroy the input.
        std::error_code same_error;
        if (std::filesystem::equivalent(filename, solution_file, same_error)) {
            std::fprintf(stderr, "Error: --write-solution names the model file %s\n",
                         solution_file.c_str());
            return 1;
        }
        FILE* out = std::fopen(solution_file.c_str(), "w");
        if (out == nullptr || std::fclose(out) != 0) {
            std::fprintf(stderr, "Error: cannot write the solution to %s\n", solution_file.c_str());
            return 1;
        }
    }

    mipx::LpProblem lp;
    try {
        lp = mipx::readModel(filename, model_format);
    } catch (const mipx::ModelFormatError& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        // A compressed LP file is the one format error --format cannot
        // fix: neither reader takes it, and the error already says to
        // decompress the file.
        const bool compressed_lp =
            mipx::detectModelFormat(filename) == mipx::ModelFormat::Lp &&
            mipx::io_detail::stripCompressionSuffix(filename).size() != filename.size();
        if (model_format == mipx::ModelFormat::Auto && !compressed_lp) {
            // Only worth saying when the reader was guessed from the
            // extension. Spelled out in full because the model file has to be
            // the first argument -- "--format lp model.lp" is rejected with
            // "Unknown argument: lp", so a bare flag name would send the user
            // straight into that.
            std::fprintf(stderr,
                         "Hint: force a reader with "
                         "'mipx-solve %s --format mps|lp' "
                         "(the model file must come first).\n",
                         filename.c_str());
        }
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }

    try {
        if (relax_integrality) {
            for (auto& t : lp.col_type) {
                t = mipx::VarType::Continuous;
            }
            // Dropping SOS and indicator constraints relaxes the model as
            // well; kept, they would send it back to the MIP solver.
            lp.sos_constraints.clear();
            lp.indicator_constraints.clear();
        }
        mipx::Logger log;
        // SOS and indicator constraints on continuous columns still make a
        // MIP: MipSolver linearizes them with binaries, where the LP path
        // would drop them (#254).
        const bool is_mip =
            lp.hasIntegers() || lp.hasNativeSos() || mipx::hasAdvancedModelFeatures(lp);
        if (objective_cutoff && !is_mip) {
            std::fprintf(stderr, "Error: --objective-cutoff needs a MIP\n");
            return 1;
        }
        // The barrier's options for an LP, but for those of a single solve.
        mipx::BarrierOptions barrier_options;
        barrier_options.legacy_simplex = legacy_lp_defaults;
        barrier_options.algorithm = barrier_augmented        ? mipx::BarrierAlgorithm::CpuAugmented
                                    : barrier_ne.has_value() ? *barrier_ne
                                    : barrier_gpu ? mipx::BarrierAlgorithm::Auto
                                                  : mipx::BarrierAlgorithm::CpuSparseCholesky;
        barrier_options.ordering = barrier_ordering;
        barrier_options.dualize = barrier_dualize;
        barrier_options.ne_max_dense_cols = barrier_dense_cols;
        barrier_options.ne_lower_updates = barrier_ne_lower_updates;
        barrier_options.gpu_ne_max_dense_cols = barrier_gpu_dense_cols;
        barrier_options.implicit_upper_bounds = barrier_implicit_bounds;
        barrier_options.crossover_pushes = barrier_crossover_pushes;
        barrier_options.gondzio_correctors = barrier_gondzio;
        barrier_options.newton_refine_steps = barrier_newton_refine;
        barrier_options.homogeneous = barrier_hsd;
        barrier_options.initial_point = barrier_initial_point;
        const mipx::PresolveOptions presolve_defaults =
            presolveDefaults(is_mip, lp_mode, mipx::barrierMayUseGpu(barrier_options));
        mipx::PresolveOptions presolve_opts =
            resolvePresolveRules(is_mip, presolve_defaults, legacy_lp_defaults, presolve_rules);
        if (presolve_probing_time) {
            presolve_opts.probing_time_limit = *presolve_probing_time;
        }
        if (time_limit >= 0.0) {
            // HiGHS's factorization budget for dependent equations, as
            // PresolveOptions asks of a caller with a time limit.
            presolve_opts.dependent_equations_time_limit =
                std::max(1.0, std::min(0.01 * time_limit, 100.0));
        }
        if (presolve && verbose) {
            if (const auto rules =
                    formatPresolveRuleFlags(presolve_opts, presolve_defaults, true, true);
                !rules.empty()) {
                log.log("Presolve opt-in rules: %s\n", rules.c_str());
            }
            // Switching an LP-only default rule off changes nothing on a MIP.
            if (const auto rules =
                    formatPresolveRuleFlags(presolve_opts, presolve_defaults, false, !is_mip);
                !rules.empty()) {
                log.log("Presolve default rules off: %s\n", rules.c_str());
            }
        }

        if (is_mip) {
            // MIP solve — MipSolver prints its own banner.
            mipx::MipSolver solver;
            const bool collect_rapid_learning_bench_stats =
                print_rapid_learning_bench_stats && verbose && num_threads <= 1;
            const bool collect_conflict_bench_stats =
                (print_conflict_bench_stats || collect_rapid_learning_bench_stats) &&
                num_threads <= 1;
            solver.setNumThreads(num_threads);
            if (time_limit >= 0.0) {
                solver.setTimeLimit(time_limit);
            }
            solver.setNodeLimit(node_limit);
            solver.setGapTolerance(gap_tol);
            if (objective_cutoff && verbose) {
                log.log("Objective cutoff: %.17g\n", *objective_cutoff);
            }
            solver.setObjectiveCutoff(objective_cutoff);
            solver.setVerbose(verbose);
            solver.setPresolve(presolve);
            solver.setRootPresolveOptions(presolve_opts);
            if (legacy_lp_defaults) {
                solver.setLpOptions(mipx::DualSimplexOptions::legacy());
                solver.setLegacyCrossoverSimplex(true);
            }
            solver.setCutsEnabled(cuts_enabled);
            solver.setDualRowPriceActualWork(dual_row_price_actual_work);
            if (dual_retain_dse_weights) {
                solver.setDualRetainDseWeights(*dual_retain_dse_weights);
            }
            if (dual_devex_stall_switch) {
                auto lp_opts = solver.getLpOptions();
                lp_opts.devex_stall_dse_switch_pivots = *dual_devex_stall_switch;
                solver.setLpOptions(lp_opts);
            }
            if (!dual_option_assignments.empty()) {
                // Last, as on an LP solve, and on top of the search's own
                // options, mip(), not an LP's.
                auto lp_opts = solver.getLpOptions();
                lp_opts.row_price_actual_work = dual_row_price_actual_work;
                setIfGiven(lp_opts.retain_dse_weights, dual_retain_dse_weights);
                for (const auto& assignment : dual_option_assignments) {
                    // Checked when parsed, so this cannot fail.
                    (void)mipx::setDualSimplexOption(lp_opts, assignment);
                }
                solver.setLpOptions(lp_opts);
                // The solver sets these two over its LP options.
                solver.setDualRowPriceActualWork(lp_opts.row_price_actual_work);
                solver.setDualRetainDseWeights(lp_opts.retain_dse_weights);
            }
            if (lp_mode == LpMode::Barrier) {
                solver.setRootLpPolicy(mipx::RootLpPolicy::BarrierRoot);
            } else if (lp_mode == LpMode::Pdlp) {
                solver.setRootLpPolicy(mipx::RootLpPolicy::PdlpRoot);
            } else if (lp_mode == LpMode::Concurrent) {
                solver.setRootLpPolicy(mipx::RootLpPolicy::ConcurrentRootExperimental);
            } else {
                solver.setRootLpPolicy(mipx::RootLpPolicy::DualDefault);
            }
            solver.setBarrierUseGpu(barrier_gpu);
            solver.setBarrierOrdering(barrier_ordering);
            solver.setBarrierDualize(barrier_dualize);
            solver.setBarrierGpuThresholds(barrier_gpu_min_rows, barrier_gpu_min_nnz);
            solver.setParallelMode(parallel_mode);
            solver.setPersistentTreeWorkers(persistent_tree_workers);
            solver.setDeterministicBatchBranching(deterministic_batch_branching);
            solver.setHeuristicSeed(heuristic_seed);
            solver.setRootHeuristicThresholds(root_heur_max_int_inf, root_heur_max_int_vars);
            if (root_feasjump_restarts) {
                solver.setRootFeasibilityJumpRestarts(*root_feasjump_restarts);
            }
            if (root_lp_rounding_iterations) {
                solver.setRootLpRoundingIterLimit(*root_lp_rounding_iterations);
            }
            if (pre_root_fj) {
                solver.setPreRootFeasibilityJumpEnabled(*pre_root_fj);
            }
            if (pre_root_fj_fresh_retries) {
                solver.setPreRootFeasibilityJumpFreshRetries(*pre_root_fj_fresh_retries);
            }
            if (pre_root_fj_fresh_work) {
                solver.setPreRootFeasibilityJumpFreshWork(*pre_root_fj_fresh_work);
            }
            if (pre_root_fj_objective_work) {
                solver.setPreRootFeasibilityJumpObjectiveWork(*pre_root_fj_objective_work);
            }
            if (loaded_fj) {
                solver.setFeasibilityJumpBeforePresolve(*loaded_fj);
            }
            if (root_submip) {
                solver.setRootSubMipsEnabled(*root_submip);
            }
            if (submip_rins) {
                solver.setSubMipRinsEnabled(*submip_rins);
            }
            if (submip_rins_own_allowance) {
                solver.setSubMipRinsOwnAllowance(*submip_rins_own_allowance);
            }
            if (submip_rins_iteration_limit) {
                solver.setSubMipRinsIterationLimit(*submip_rins_iteration_limit);
            }
            if (submip_stall_nodes) {
                solver.setSubMipStallNodes(*submip_stall_nodes);
            }
            if (submip_plunge_depth) {
                solver.setSubMipPlungeDepth(*submip_plunge_depth);
            }
            if (nested_submip_cut_rounds) {
                solver.setNestedSubMipCutRounds(*nested_submip_cut_rounds);
            }
            if (submip_rens) {
                solver.setSubMipRensEnabled(*submip_rens);
            }
            solver.setPreRootLpFreeEnabled(pre_root_lpfree);
            solver.setPreRootLpFreeWorkBudget(pre_root_work);
            solver.setPreRootLpFreeMaxRounds(pre_root_rounds);
            solver.setPreRootLpFreeEarlyStop(pre_root_early_stop);
            solver.setPreRootLpLightEnabled(pre_root_lplight);
            solver.setPreRootPortfolioEnabled(pre_root_portfolio);
            solver.setConflictsEnabled(conflicts_enabled);
            solver.setConflictWatchesEnabled(conflict_watches);
            solver.setConflictActivityBranchingEnabled(conflict_activity_branching);
            solver.setConflictBranchOverrideEnabled(conflict_branch_override);
            solver.setConflictRestartThreshold(conflict_restart_threshold);
            solver.setGeometricRestartsEnabled(geometric_restarts);
            solver.setIncumbentGuidedRestartsEnabled(incumbent_guided_restarts);
            solver.setRestartBranchDiversificationEnabled(restart_branch_diversification);
            solver.setBoundConflictLearningEnabled(bound_conflict_learning);
            solver.setReconvergenceCutsEnabled(reconvergence_cuts);
            solver.setConflictRayShorteningEnabled(conflict_ray_shortening);
            solver.setConflictLpProofsEnabled(conflict_lp_proofs);
            solver.setLpObjectiveCutoffEnabled(lp_objective_cutoff);
            solver.setConflictBenchStats(collect_conflict_bench_stats);
            solver.setRapidLearningBenchStats(collect_rapid_learning_bench_stats);
            solver.setIncumbentLogEnabled(log_incumbents);
            solver.setPreLpPropagationEnabled(pre_lp_propagation);
            solver.setPreLpPropagationBoundsEnabled(pre_lp_propagation_bounds);
            solver.setTreePresolveEnabled(tree_presolve_enabled);
            solver.setDeterministicTreePresolve(deterministic_tree_presolve);
            solver.setParallelConflicts(parallel_conflicts);
            solver.setTreePresolveAutoTuning(tree_presolve_auto);
            solver.setTreePresolveControls(tree_presolve_max_depth, tree_presolve_min_frac,
                                           tree_presolve_depth_frequency);
            solver.setTreeCutsEnabled(tree_cuts_enabled);
            solver.setTreeCutPropagationEnabled(tree_cut_propagation);
            solver.setParallelTreeCuts(parallel_tree_cuts);
            solver.setParallelRootCuts(parallel_root_cuts);
            solver.setParallelStrongBranching(parallel_strong_branching);
            solver.setPortfolioArms(portfolio_arms);
            solver.setConcurrentRootHeuristics(concurrent_root_heuristics);
            if (objective_propagation) {
                solver.setObjectivePropagationEnabled(*objective_propagation);
            }
            solver.setObjectiveIntegralityEnabled(objective_integrality);
            solver.setTreePseudocostsEnabled(tree_pseudocosts);
            solver.setBranchScoreMode(branch_score_mode);
            solver.setProbeStart(probe_start);
            solver.setStrongBranchLpBudgetEnabled(strong_branch_lp_budget);
            solver.setProbeUntilBestReliable(probe_until_best_reliable);
            solver.setProbeEveryUnreliable(probe_every_unreliable);
            if (strong_branch_reliability) {
                solver.setStrongBranchReliability(*strong_branch_reliability);
            }
            solver.setTightenRefutedSidesEnabled(tighten_refuted_sides);
            solver.setInheritBoundsEnabled(inherit_bounds);
            solver.setDirectionalInferenceEnabled(directional_inference);
            solver.setBranchSubtreeHistoryEnabled(branch_subtree_history);
            solver.setInferenceBranchCoverageEnabled(inference_branch_coverage);
            solver.setInferenceBranchScoreEnabled(inference_branch_score);
            solver.setBranchCutoffStatsEnabled(branch_cutoff_stats);
            solver.setBranchDualDegeneracyEnabled(branch_dual_degeneracy);
            solver.setBranchCutoffScoreMode(branch_cutoff_score);
            solver.setSerialNodePolicyOverride(serial_node_policy);
            solver.setCompactNodeQueue(compact_node_queue);
            solver.setCutStrengthening(cut_strengthening);
            solver.setRootCutRecheck(root_cut_recheck);
            solver.setRootCutOrthogonalSelection(root_cut_orthogonal_selection);
            solver.setRootCutRetryBackoff(root_cut_retry_backoff);
            solver.setCutEffortMode(cut_effort);
            if (root_cut_rounds || root_cuts_per_round || root_cuts_per_family ||
                root_cut_time_share) {
                // A limit not given stays what the effort mode takes by default.
                mipx::RootCutLimits limits = solver.getRootCutLimits();
                limits.rounds = root_cut_rounds.value_or(limits.rounds);
                limits.cuts_per_round = root_cuts_per_round.value_or(limits.cuts_per_round);
                limits.cuts_per_family = root_cuts_per_family.value_or(limits.cuts_per_family);
                limits.time_share = root_cut_time_share.value_or(limits.time_share);
                solver.setRootCutLimits(limits);
            }
            solver.setRootCutPropagationEnabled(root_cut_propagation);
            solver.setRootCutInferenceEnabled(root_cut_inference);
            solver.setRootInactiveCutPropagationEnabled(root_inactive_cut_propagation);
            solver.setRootCutoffFeedbackEnabled(root_cutoff_feedback);
            solver.setPropagationSchedulerEnabled(propagation_scheduler);
            solver.setRootCutPropagationRowBudget(root_cut_propagation_row_budget);
            solver.setRootFlowCoverEnabled(root_flow_cover);
            solver.setRootAggregateCuts(root_aggregate_cuts);
            solver.setCmirDeltaSearch(cmir_delta_search);
            solver.setImpliedBoundProbing(implbd_probing);
            solver.setModKAggregation(modk_aggregation);
            solver.setPathCuts(path_cuts);
            solver.setTableauCuts(tableau_cuts);
            solver.setCliqueSearch(clique_search);
            solver.setRowVariableBounds(row_variable_bounds);
            solver.setCutGenerationCovers(cutgen_covers);
            if (cutoff_probing) {
                solver.setCutoffProbing(*cutoff_probing);
            }
            if (cutoff_probing_work) {
                solver.setCutoffProbingWorkLimit(*cutoff_probing_work);
            }
            if (root_restart) {
                solver.setRootRestart(*root_restart);
            }
            solver.setEarlyRootRestart(early_root_restart);
            solver.setRootFixingAfterHeuristics(root_fixing_after_heuristics);
            if (restart_cuts) {
                solver.setRestartCuts(*restart_cuts);
            }
            if (root_cut_cost_perturbation) {
                solver.setRootCutCostPerturbation(*root_cut_cost_perturbation);
            }
            if (root_cut_stall_cost_perturbation) {
                solver.setRootCutStallCostPerturbation(*root_cut_stall_cost_perturbation);
            }
            if (root_cut_removal) {
                solver.setRootCutRemoval(*root_cut_removal);
            }
            solver.setNodeCuts(node_cuts);
            solver.setNodeTableauCuts(node_tableau_cuts);
            solver.setProbingEnabled(probing_enabled);
            if (probing_rounds) {
                solver.setProbingMaxRounds(*probing_rounds);
            }
            if (probing_probes) {
                solver.setProbingMaxProbesPerRound(*probing_probes);
            }
            if (probing_time) {
                solver.setProbingTimeLimit(*probing_time);
            }
            if (probing_work) {
                solver.setProbingWorkLimit(*probing_work);
            }
            if (probing_implications) {
                solver.setProbingImplications(*probing_implications);
            }
            if (probing_vubs) {
                solver.setProbingVariableBounds(*probing_vubs);
            }
            solver.setSystematicProbingEnabled(systematic_probing);
            if (systematic_probing_pairs) {
                solver.setSystematicProbingMaxPairs(*systematic_probing_pairs);
            }
            if (systematic_probing_rows) {
                solver.setSystematicProbingRowsPerBranch(*systematic_probing_rows);
            }
            solver.setRootRapidLearningEnabled(root_rapid_learning);
            solver.setRootLearningAllowance(root_learning_allowance);
            solver.setRestartOverheadAllowance(restart_overhead_allowance);
            if (rapid_learning_nodes) {
                solver.setRootRapidLearningMaxNodes(*rapid_learning_nodes);
            }
            if (rapid_learning_rows) {
                solver.setRootRapidLearningRowBudget(*rapid_learning_rows);
            }
            solver.setRootLpLookaheadEnabled(root_lp_lookahead);
            solver.setTreeBranchLookaheadProbeCap(tree_branch_lookahead_probes);
            if (root_lp_lookahead_depth) {
                solver.setRootLpLookaheadDepth(*root_lp_lookahead_depth);
            }
            if (root_lp_lookahead_work) {
                solver.setRootLpLookaheadWork(*root_lp_lookahead_work);
            }
            if (clique_max_binaries) {
                solver.setCliqueMaxBinaries(*clique_max_binaries);
            }
            if (clique_table_enabled) {
                solver.setCliqueTableEnabled(*clique_table_enabled);
            }
            if (plunge_depth || plunge_bound_quotient) {
                // The setter takes both; whichever was not given keeps the
                // solver's default.
                solver.setPlungeControls(
                    plunge_depth.value_or(solver.getPlungeMaxDepth()),
                    plunge_bound_quotient.value_or(solver.getPlungeBoundQuotient()));
            }
            if (plunge_gap_quotient) {
                solver.setPlungeGapQuotient(*plunge_gap_quotient);
            }
            if (best_bound_interval) {
                solver.setBestBoundInterval(*best_bound_interval);
            }
            if (incumbent_dive) {
                solver.setIncumbentDive(*incumbent_dive);
            }
            solver.setSymmetryEnabled(symmetry_enabled);
            solver.setExactRefinementMode(exact_refine_mode);
            solver.setExactRefinementRationalCheck(exact_rational_check);
            solver.setExactRefinementWarningTolerance(exact_warning_tol);
            solver.setExactRefinementCertificateTolerance(exact_cert_tol);
            solver.setExactRefinementMaxRounds(exact_max_rounds);
            solver.setExactRefinementRepairPasses(exact_repair_passes);
            solver.setExactRefinementRationalScale(exact_rational_scale);
            solver.setSearchProfile(search_profile);
            solver.setSos2AdjacentIntervals(sos2_adjacent_intervals);
            solver.setSos1NativeBranching(sos1_native_branching);
            solver.setSos2NativeBranching(sos2_native_branching);
            solver.setSos2Propagation(sos2_propagation);
            solver.load(lp);
            auto result = solver.solve();
            const char* parallel_mode_name = (parallel_mode == mipx::ParallelMode::Deterministic)
                                                 ? "deterministic"
                                                 : "opportunistic";
            const char* search_profile_name = "default";
            if (search_profile == mipx::SearchProfile::Stable) {
                search_profile_name = "stable";
            } else if (search_profile == mipx::SearchProfile::Aggressive) {
                search_profile_name = "aggressive";
            }
            log.log(
                "Run profile: mode=%s seed=%llu threads=%d search=%s "
                "conflicts=%s conflict_ray_shortening=%s bound_conflict_learning_requested=%s "
                "conflict_lp_proofs=%s "
                "conflict_activity_branching_requested=%s conflict_restart_threshold=%d "
                "pre_lp_propagation=%s "
                "pre_lp_propagation_bounds=%s "
                "tree_presolve=%s tree_presolve_min_frac=%d "
                "tree_presolve_freq=%d tree_presolve_auto=%s tree_cuts=%s "
                "cut_strengthening=%s objective_propagation=%s clique_table=%s "
                "objective_integrality=%s "
                "tree_pseudocosts=%s balanced_branch_score=%s geometric_restarts_requested=%s\n",
                parallel_mode_name, static_cast<unsigned long long>(heuristic_seed), num_threads,
                search_profile_name, conflicts_enabled ? "on" : "off",
                conflict_ray_shortening && conflicts_enabled && num_threads <= 1 ? "on" : "off",
                bound_conflict_learning ? "on" : "off",
                conflict_lp_proofs && conflicts_enabled && num_threads <= 1 ? "on" : "off",
                conflict_activity_branching ? "on" : "off", conflict_restart_threshold,
                pre_lp_propagation ? "on" : "off", pre_lp_propagation_bounds ? "on" : "off",
                tree_presolve_enabled ? "on" : "off", tree_presolve_min_frac,
                tree_presolve_depth_frequency, tree_presolve_auto ? "on" : "off",
                tree_cuts_enabled ? "on" : "off", cut_strengthening ? "on" : "off",
                objective_propagation.value_or(true) ? "on" : "off",
                clique_table_enabled.value_or(true) ? "on" : "off",
                objective_integrality ? "on" : "off", tree_pseudocosts ? "on" : "off",
                branch_score_mode == mipx::BranchScoreMode::Balanced ? "on" : "off",
                geometric_restarts ? "on" : "off");
            if (branch_score_mode == mipx::BranchScoreMode::Product) {
                log.log("Reliability branch score: product\n");
            } else if (branch_score_mode == mipx::BranchScoreMode::Hybrid) {
                log.log("Reliability branch score: hybrid\n");
            }

            const char* status_text = "Error";
            if (result.status == mipx::Status::Optimal && result.gap_limit_reached) {
                status_text = "Gap limit";
            } else {
                switch (result.status) {
                    case mipx::Status::Optimal:
                        status_text = "Optimal";
                        break;
                    case mipx::Status::Infeasible:
                        status_text = "Infeasible";
                        break;
                    case mipx::Status::Unbounded:
                        status_text = "Unbounded";
                        break;
                    case mipx::Status::NodeLimit:
                        status_text = "Node limit";
                        break;
                    case mipx::Status::TimeLimit:
                        status_text = "Time limit";
                        break;
                    default:
                        break;
                }
            }
            log.log("Status: %s\n", status_text);
            // MipResult::objective defaults to 0, so a run that ends without an
            // incumbent (a limit hit first, or infeasibility) would print a
            // plausible-looking 0 (#224). Report it only with a solution.
            // An empty model solves to Optimal with no columns to report.
            const bool has_objective =
                !result.solution.empty() || result.status == mipx::Status::Optimal;
            if (has_objective) {
                log.log("Objective: %.10e\n", result.objective);
            } else {
                log.log("Objective: none\n");
            }
            // The solution holds the loaded columns first: linearizing SOS
            // and indicator constraints appends its own after them.
            if (!solution_file.empty()) {
                const bool has_point =
                    result.solution.size() >= static_cast<std::size_t>(lp.num_cols) &&
                    !result.solution.empty();
                if (result.status == mipx::Status::Optimal && lp.num_cols > 0 && !has_point) {
                    // As on the LP path: Optimal with no columns would mislead.
                    std::fprintf(stderr,
                                 "Error: the optimum has %zu values for %d columns; no "
                                 "solution written\n",
                                 result.solution.size(), static_cast<int>(lp.num_cols));
                    return 1;
                }
                if (!writeSolution(
                        solution_file, status_text,
                        has_objective ? std::optional<double>(result.objective) : std::nullopt, lp,
                        has_point ? &result.solution : nullptr)) {
                    std::fprintf(stderr, "Error: cannot write the solution to %s\n",
                                 solution_file.c_str());
                    return 1;
                }
            }
            log.log("Nodes: %d\n", result.nodes);
            log.log("LP iterations: %d\n", result.lp_iterations);
            log.log("Work units: %.2f\n", result.work_units);
            if (collect_conflict_bench_stats) {
                const auto& stats = solver.getConflictStats();
                log.log("Conflict bench bounds: sense=%s input_continuous_cols=%td final=%.17g\n",
                        lp.sense == mipx::Sense::Minimize ? "min" : "max",
                        std::ranges::count(lp.col_type, mipx::VarType::Continuous),
                        result.best_bound);
                log.log("Conflict bench tree: bound_learning=%d reconvergence=%d\n",
                        stats.bound_conflict_learning_in_tree, stats.reconvergence_cuts_in_tree);
                if (stats.root_bound_before_tree) {
                    log.log("Conflict bench root bound: %.17g\n", *stats.root_bound_before_tree);
                }
                log.log(
                    "Conflict bench counters: linear_clause_checks=%llu linear_literal_checks=%llu "
                    "watch_candidates=%llu "
                    "watch_body_scans=%llu watch_literal_checks=%llu lp_infeasible=%d "
                    "cutoff=%d combined=%d learned_1uip=%d reconvergence=%d "
                    "legacy_branch_overrides=%d conflict_restarts=%d\n",
                    static_cast<unsigned long long>(stats.linear_clause_checks),
                    static_cast<unsigned long long>(stats.linear_literal_checks),
                    static_cast<unsigned long long>(stats.watch_candidates),
                    static_cast<unsigned long long>(stats.watch_body_scans),
                    static_cast<unsigned long long>(stats.watch_literal_checks),
                    stats.lp_infeasible_conflicts, stats.lp_cutoff_proofs_learned,
                    stats.lp_combined_proofs_learned, stats.bound_conflicts_learned,
                    stats.reconvergence_cuts_added, stats.branch_score_overrides,
                    solver.getSearchStats().conflict_restarts);
            }
            if (collect_rapid_learning_bench_stats) {
                const auto& stats = solver.getSearchStats();
                log.log(
                    "Rapid bench summary: restarts=%d dropped=%d promotions=%d no_incumbent=%d "
                    "no_match=%d branch_eligible=%d branch_changes=%d root_branch=%d "
                    "seconds=%.9g\n",
                    stats.restarts, stats.restart_nodes_dropped, stats.incumbent_restart_promotions,
                    stats.incumbent_restart_no_incumbent, stats.incumbent_restart_no_match,
                    stats.restart_branch_eligible, stats.restart_branch_changes,
                    solver.getBranchingStats().root_branch_variable, result.time_seconds);
            }
            if (systematic_probing) {
                const auto& stats = solver.getProbingStats();
                const char* allowance_report = "";
                if (root_learning_allowance) {
                    allowance_report = stats.stopped_by_learning_allowance ? " allowance_stop=1"
                                                                           : " allowance_stop=0";
                }
                log.log(
                    "Systematic probing: down=%d up=%d rows=%llu fixings=%d implications=%d "
                    "conflicts=%d tree_fixings=%llu tree_cutoffs=%llu%s\n",
                    stats.branches_probed[0], stats.branches_probed[1],
                    static_cast<unsigned long long>(stats.row_visits), stats.fixings_found,
                    stats.implications_found, stats.checked_conflicts_published,
                    static_cast<unsigned long long>(stats.tree_implication_fixings),
                    static_cast<unsigned long long>(stats.tree_implication_cutoffs),
                    allowance_report);
            }
            if (root_rapid_learning) {
                const auto& stats = solver.getRapidLearningStats();
                constexpr auto stops =
                    std::array{"not-run",  "exhausted", "node-limit", "row-limit",
                               "no-yield", "deadline",  "infeasible", "allowance"};
                log.log(
                    "Root rapid learning: stop=%s nodes=%d rows=%d empty_blocks=%d "
                    "bounds=%llu conflicts=%d incumbents=%d rejected_proofs=%llu "
                    "duplicate_conflicts=%d rejected_incumbents=%d "
                    "tree_tightenings=%llu tree_cutoffs=%llu\n",
                    stops[static_cast<std::size_t>(stats.stop)], stats.nodes, stats.row_visits,
                    stats.empty_blocks, static_cast<unsigned long long>(stats.bounds_imported),
                    stats.conflicts_imported, stats.incumbents_imported,
                    static_cast<unsigned long long>(stats.proofs_rejected),
                    stats.duplicate_conflicts, stats.incumbents_rejected,
                    static_cast<unsigned long long>(stats.tree_conflict_tightenings),
                    static_cast<unsigned long long>(stats.tree_conflict_cutoffs));
            }
            if (tree_branch_lookahead_probes > 0) {
#ifdef MIPX_HAS_TBB
                if (num_threads > 1) {
                    log.log("Tree branch look-ahead unavailable for parallel search\n");
                } else
#endif
                {
                    const auto& stats = solver.getBranchingStats().tree_lookahead;
                    log.log(
                        "Tree branch look-ahead: compared=%d changes=%d lp_solves=%d "
                        "lp_iterations=%d lp_work=%.6f\n",
                        stats.comparisons, stats.selection_changes, stats.lp_solves,
                        stats.lp_iterations, stats.lp_work_units);
                }
            }
            if (root_lp_lookahead) {
                const auto& stats = solver.getRootLpLookaheadStats();
                constexpr auto stops =
                    std::array{"not-run", "exhausted", "work-limit", "deadline", "allowance"};
                mipx::Int gains = 0;
                mipx::Int depth = 0;
                for (const auto& sample : stats.samples) {
                    gains += sample.gain_per_unit.has_value();
                    depth = std::max(depth, sample.branch.level);
                }
                log.log(
                    "Root LP look-ahead: stop=%s depth=%d rows=%d lp_solves=%d lp_iters=%d "
                    "gains=%d conflicts=%d rejected_proofs=%d duplicate_conflicts=%d "
                    "root_branch=%d\n",
                    stops[static_cast<std::size_t>(stats.stop)], depth, stats.row_visits,
                    stats.lp_solves, stats.lp_iterations, gains, stats.conflicts_imported,
                    stats.proofs_rejected, stats.duplicate_conflicts,
                    solver.getBranchingStats().root_branch_variable);
            }
            if (root_learning_allowance) {
                const auto& usage = solver.getRootLearningUsage();
                log.log("Root learning allowance: seconds=%.6f work=%llu\n", usage.seconds,
                        static_cast<unsigned long long>(usage.work));
            }
            if (restart_overhead_allowance) {
                const auto& usage = solver.getRestartOverheadUsage();
                const auto& stats = solver.getRestartOverheadStats();
                log.log(
                    "Restart overhead allowance: seconds=%.6f work=%llu skipped_budget=%llu "
                    "skipped_small_frontier=%llu skipped_recent_progress=%llu\n",
                    usage.seconds, static_cast<unsigned long long>(usage.work),
                    static_cast<unsigned long long>(stats.skipped_budget),
                    static_cast<unsigned long long>(stats.skipped_small_frontier),
                    static_cast<unsigned long long>(stats.skipped_recent_progress));
            }
            if (print_det_heur_gate) {
                log.log("Deterministic tree heuristic gate openings: %llu\n",
                        static_cast<unsigned long long>(
                            solver.getSearchStats().det_heur_gate_openings));
            }
            if (branch_subtree_history) {
                const auto& history = solver.getBranchSubtreeHistory();
                if (history.empty()) {
                    log.log("Branch subtree history: no samples collected\n");
                }
                const auto report = [&](std::size_t column, const char* label,
                                        const mipx::MipDirectionalSubtreeStats& stats) {
                    if (stats.closed == 0 && stats.unqualified == 0 &&
                        stats.unfinished_at_node_limit == 0) {
                        return;
                    }
                    log.log(
                        "Branch subtree column=%zu direction=%s closed=%llu nodes=%llu "
                        "lp_iterations=%llu queued_prunes=%llu unqualified=%llu unfinished=%llu\n",
                        column, label, static_cast<unsigned long long>(stats.closed),
                        static_cast<unsigned long long>(stats.processed_nodes),
                        static_cast<unsigned long long>(stats.lp_iterations),
                        static_cast<unsigned long long>(stats.queued_prunes),
                        static_cast<unsigned long long>(stats.unqualified),
                        static_cast<unsigned long long>(stats.unfinished_at_node_limit));
                };
                for (std::size_t column = 0; column < history.size(); ++column) {
                    report(column, "down", history[column].down);
                    report(column, "up", history[column].up);
                }
            }
            if (directional_inference) {
                const auto& columns = solver.getBranchInferenceStats();
                const auto report = [&](const char* direction, auto member) {
                    mipx::MipDirectionalInferenceStats total;
                    for (const auto& column : columns) {
                        const auto& stats = column.*member;
                        total.samples += stats.samples;
                        total.tightened_columns += stats.tightened_columns;
                        total.cutoffs += stats.cutoffs;
                        total.skipped += stats.skipped;
                    }
                    const double mean = total.samples == 0
                                            ? 0.0
                                            : static_cast<double>(total.tightened_columns) /
                                                  static_cast<double>(total.samples);
                    log.log(
                        "Directional inference %s: samples=%llu mean=%.6f "
                        "cutoffs=%llu skipped=%llu\n",
                        direction, static_cast<unsigned long long>(total.samples), mean,
                        static_cast<unsigned long long>(total.cutoffs),
                        static_cast<unsigned long long>(total.skipped));
                };
                report("down", &mipx::MipBranchInferenceStats::down);
                report("up", &mipx::MipBranchInferenceStats::up);
            }
            bool print_inference_branch_coverage = inference_branch_coverage;
#ifdef MIPX_HAS_TBB
            if (print_inference_branch_coverage && num_threads > 1) {
                log.log("Inference branch coverage unavailable for parallel search\n");
                print_inference_branch_coverage = false;
            }
#endif
            if (print_inference_branch_coverage) {
                const auto& coverage = solver.getBranchInferenceCoverageStats();
                const auto report = [&](const char* name, const mipx::InferenceCoveragePath& path) {
                    for (std::size_t i = 0; i < path.bands.size(); ++i) {
                        const auto& band = path.bands[i];
                        log.log(
                            "Inference branch coverage %s gap=%d%%: decisions=%llu "
                            "close=%llu ready=%llu favored=%llu\n",
                            name, path.kGapPercents[i],
                            static_cast<unsigned long long>(path.decisions),
                            static_cast<unsigned long long>(band.close),
                            static_cast<unsigned long long>(band.ready),
                            static_cast<unsigned long long>(band.favored));
                    }
                };
                report("reliable", coverage.reliable);
                report("fallback", coverage.fallback);
            }
            if (inference_branch_score) {
#ifdef MIPX_HAS_TBB
                if (num_threads > 1) {
                    log.log("Inference branch score unavailable for parallel search\n");
                } else
#endif
                {
                    const auto& coverage = solver.getBranchInferenceCoverageStats();
                    const auto report = [&](const char* name,
                                            const mipx::InferenceCoveragePath& path) {
                        log.log("Inference branch score %s: changes=%llu survived=%llu\n", name,
                                static_cast<unsigned long long>(path.selection_changes),
                                static_cast<unsigned long long>(path.surviving_changes));
                    };
                    report("reliable", coverage.reliable);
                    report("fallback", coverage.fallback);
                }
            }
            if (branch_dual_degeneracy) {
#ifdef MIPX_HAS_TBB
                if (num_threads > 1) {
                    log.log("Branch dual degeneracy unavailable for parallel search\n");
                } else
#endif
                {
                    const auto& stats = solver.getBranchDualDegeneracyStats();
                    log.log(
                        "Branch dual degeneracy: eligible=%llu zero_reduced_cost=%llu "
                        "unavailable=%llu histogram (10 deciles, then exactly 1):",
                        static_cast<unsigned long long>(stats.eligible),
                        static_cast<unsigned long long>(stats.zero_reduced_cost),
                        static_cast<unsigned long long>(stats.unavailable));
                    for (auto count : stats.histogram) {
                        log.log(" %llu", static_cast<unsigned long long>(count));
                    }
                    log.log("\n");
                }
            }
            if (branch_cutoff_stats) {
#ifdef MIPX_HAS_TBB
                if (num_threads > 1) {
                    log.log("Child LP cutoff statistics unavailable for parallel search\n");
                } else
#endif
                {
                    const auto& columns = solver.getBranchCutoffStats();
                    const auto report = [&](const char* name, auto member) {
                        mipx::MipDirectionalCutoffStats total;
                        for (const auto& column : columns) {
                            total.qualified_attempts += (column.*member).qualified_attempts;
                            total.cutoffs += (column.*member).cutoffs;
                        }
                        log.log("Child LP cutoffs %s: qualified_attempts=%llu cutoffs=%llu\n", name,
                                static_cast<unsigned long long>(total.qualified_attempts),
                                static_cast<unsigned long long>(total.cutoffs));
                    };
                    report("down", &mipx::MipBranchCutoffStats::down);
                    report("up", &mipx::MipBranchCutoffStats::up);
                }
            }
            if (branch_cutoff_score != mipx::BranchCutoffScoreMode::Off) {
#ifdef MIPX_HAS_TBB
                if (num_threads > 1) {
                    log.log("Child cutoff branch score unavailable for parallel search\n");
                } else
#endif
                {
                    const auto& stats = solver.getBranchCutoffComparisonStats();
                    const auto report = [&](const char* name,
                                            const mipx::CutoffComparisonPath& path) {
                        log.log(
                            "Child cutoff branch score %s: decisions=%llu ready_pairs=%llu "
                            "favored=%llu changes=%llu survived=%llu\n",
                            name, static_cast<unsigned long long>(path.decisions),
                            static_cast<unsigned long long>(path.ready_pairs),
                            static_cast<unsigned long long>(path.favored_decisions),
                            static_cast<unsigned long long>(path.selection_changes),
                            static_cast<unsigned long long>(path.surviving_changes));
                    };
                    report("reliable", stats.reliable);
                    report("fallback", stats.fallback);
                }
            }
            if (serial_node_policy) {
                const auto& stats = solver.getSerialNodePolicyStats();
                if (stats.policy) {
                    log.log(
                        "Serial node policy %s: selected=%d closed=%d queue_pruned=%d "
                        "incumbents=%d restarts=%d proof_bound_gain=%.10g proof_completed=%s\n",
                        serial_node_policy_name, stats.nodes_selected, stats.nodes_closed,
                        stats.nodes_pruned_from_queue, stats.incumbents_accepted, stats.restarts,
                        stats.proof_bound_improvement, stats.proof_completed ? "yes" : "no");
                } else {
                    log.log("Serial node policy %s: no serial queue processed\n",
                            serial_node_policy_name);
                }
            }
            log.log("Time: %.2fs\n", result.time_seconds);
        } else {
            // LP solve — print banner from CLI.
            log.log("mipx v0.3\n");

            unsigned logical = std::thread::hardware_concurrency();
            const char* tbb_str = "";
            const char* simd_str = "";
#ifdef MIPX_HAS_TBB
            tbb_str = ", TBB";
#endif
#ifdef __AVX512F__
            simd_str = ", AVX-512";
#elif defined(__AVX2__)
            simd_str = ", AVX2";
#elif defined(__AVX__)
            simd_str = ", AVX";
#elif defined(__SSE4_2__)
            simd_str = ", SSE4.2";
#endif
            log.log("Thread count: %u logical processors, using up to 1 thread%s%s\n", logical,
                    tbb_str, simd_str);

            // Presolve.
            // Activity tightening can box one-sided columns, adding rows to
            // the barrier's standard form or degrading its crossover basis (#444).
            presolve_opts.enable_activity_bound_tightening = lp_mode != LpMode::Barrier;
            // The zero-cost columns these two rules leave one-sided stall the
            // dual simplex (#843).
            presolve_opts.keep_zero_cost_implied_bounds =
                lp_mode == LpMode::Dual && !legacy_lp_defaults &&
                (presolve_opts.enable_aggregator || presolve_opts.enable_doubleton_fill_in);
            mipx::Presolver presolver;
            presolver.setOptions(presolve_opts);
            auto working = lp;
            bool did_presolve = false;
            if (presolve) {
                working = presolver.presolve(lp);
                const auto& stats = presolver.stats();
                // A presolve that stopped on infeasibility leaves a half-reduced
                // model with no postsolve to match. Solve the original instead,
                // so the verdict comes from the LP solver on the real model.
                if (presolver.isInfeasible()) {
                    working = lp;
                } else if (stats.vars_removed > 0 || stats.rows_removed > 0) {
                    did_presolve = true;
                } else {
                    if (stats.gave_up_emptied_row) {
                        log.log(
                            "Presolve: gave up, a miss is too small to tell from its own rounding "
                            "(#679, #942)\n");
                    }
                    working = lp;
                }
            }

            log.log("Solving LP with:\n");
            log.log("  %d rows, %d cols, %d nonzeros\n", working.num_rows, working.num_cols,
                    working.matrix.numNonzeros());
            log.log("\n");

            if (did_presolve) {
                const auto& stats = presolver.stats();
                log.log(
                    "Presolve: %d vars removed, %d rows removed, "
                    "%d bounds tightened, %d rounds (%d changed), %.3fs "
                    "[rules: %s] [examined: %d rows, %d cols]\n\n",
                    stats.vars_removed, stats.rows_removed, stats.bounds_tightened, stats.rounds,
                    stats.rounds_with_changes, stats.time_seconds,
                    mipx::formatPresolveRuleChanges(stats).c_str(), stats.rows_examined,
                    stats.cols_examined);
            }

            struct LpRun {
                mipx::LpResult result;
                std::vector<mipx::Real> primals;
                // Under --lp-folding-crossover only.
                std::vector<mipx::Real> reduced_costs;
                bool used_gpu = false;
                std::string error;
                // Set by the dual simplex only: which pivot-row kernel ran.
                std::optional<mipx::DualSimplexSolver::RowPriceStats> row_price;
                // The second work counter, filled under --dual-path-stats (#622).
                std::optional<mipx::DualSimplexSolver::ActualWorkStats> actual_work;
                std::optional<mipx::DualSimplexSolver::DseFallbackStats> dse_fallbacks;
                mipx::DualSimplexSolver::ChuzrStats chuzr{};
                std::optional<mipx::DualSimplexSolver::DegeneracyStats> degeneracy;
                bool infeasible_at_final_tol = false;
                std::optional<mipx::DualSimplexSolver::BasisStartStats> basis_start;
                // Factorizations: all of them, and the scheduled ones by trigger.
                struct Refactors {
                    mipx::Int total = 0;
                    mipx::Int update_limit = 0;
                    mipx::Int update_cost = 0;
                    mipx::Int update_work = 0;
                };
                std::optional<Refactors> refactors;
                // Every factorization by cause (--dual-path-stats); the last
                // solve's own after a re-solve.
                std::optional<mipx::DualSimplexSolver::RefactorStats> refactor_causes;
                // Set by --lazy-rows.
                std::optional<mipx::LazyRowsStats> lazy;
                // Set by --sifting.
                std::optional<mipx::SiftingStats> sift;
                // Solves made by lazy rows or sifting.
                mipx::Int inner_solves = 0;
            };
            // Adds the counts of `earlier` to `run`'s.
            auto addCounts = [](LpRun& run, const LpRun& earlier) {
                if (run.actual_work && earlier.actual_work) {
                    run.actual_work->add(*earlier.actual_work);
                }
                if (run.row_price && earlier.row_price) {
                    run.row_price->sparse_assemblies += earlier.row_price->sparse_assemblies;
                    run.row_price->dense_assemblies += earlier.row_price->dense_assemblies;
                    run.row_price->fill_in_fallbacks += earlier.row_price->fill_in_fallbacks;
                    run.row_price->untracked_assemblies += earlier.row_price->untracked_assemblies;
                }
                if (run.dse_fallbacks && earlier.dse_fallbacks) {
                    run.dse_fallbacks->cost += earlier.dse_fallbacks->cost;
                    run.dse_fallbacks->degenerate += earlier.dse_fallbacks->degenerate;
                    run.dse_fallbacks->density += earlier.dse_fallbacks->density;
                    run.dse_fallbacks->weight_error += earlier.dse_fallbacks->weight_error;
                    run.dse_fallbacks->devex_frameworks += earlier.dse_fallbacks->devex_frameworks;
                    run.dse_fallbacks->devex_stall_switches +=
                        earlier.dse_fallbacks->devex_stall_switches;
                }
                // Only the fields the Pivots and Box phase 1 lines print are
                // summed; the others hold the re-solve's own counts.
                if (run.degeneracy && earlier.degeneracy) {
                    run.degeneracy->dual_pivots += earlier.degeneracy->dual_pivots;
                    run.degeneracy->primal_pivots += earlier.degeneracy->primal_pivots;
                    run.degeneracy->retry_iterations += earlier.degeneracy->retry_iterations;
                    run.degeneracy->cost_shifted_columns +=
                        earlier.degeneracy->cost_shifted_columns;
                    run.degeneracy->box_phase1_iterations +=
                        earlier.degeneracy->box_phase1_iterations;
                }
                if (run.refactors && earlier.refactors) {
                    run.refactors->total += earlier.refactors->total;
                    run.refactors->update_limit += earlier.refactors->update_limit;
                    run.refactors->update_cost += earlier.refactors->update_cost;
                    run.refactors->update_work += earlier.refactors->update_work;
                }
            };
            // The counters `solver` keeps of its last solve.
            auto readCounts = [](LpRun& run, const mipx::DualSimplexSolver& solver) {
                run.row_price = solver.getRowPriceStats();
                run.actual_work = solver.getActualWorkStats();
                run.dse_fallbacks = solver.getDseFallbackStats();
                run.chuzr = solver.getChuzrStats();
                run.degeneracy = solver.getDegeneracyStats();
                run.infeasible_at_final_tol = solver.infeasibleAtFinalPrimalTol();
                run.basis_start = solver.basisStartStats();
                const auto& rs = solver.getRefactorStats();
                run.refactor_causes = rs;
                run.refactors = LpRun::Refactors{
                    .total = rs.start + rs.update_limit + rs.update_cost + rs.update_work +
                             rs.growth + rs.ft_unstable + rs.pivot_rejected + rs.pivot_mismatch +
                             rs.empty_ratio_test + rs.no_bfrt_group + rs.ray_guard +
                             rs.singular_recovery + rs.singular_backtrack + rs.degenerate_stall +
                             rs.bfrt_high_flip + rs.stall_restart + rs.cold_restore +
                             rs.unscaled_cleanup + rs.edits,
                    .update_limit = rs.update_limit,
                    .update_cost = rs.update_cost,
                    .update_work = rs.update_work};
            };
            // Lazy rows or sifting for the first solve only: a solve in its
            // place is plain.
            bool split_now = lazy_rows || sifting;
            // PDLP's Optimal holds its tolerance, relative to the sides of the
            // model as loaded, in every model its point is read back into
            // (#813).
            const mipx::Real loaded_bound_norm =
                lp_mode == LpMode::Pdlp ? mipx::pdlpBoundNorm(lp, pdlp_options.optimality_norm)
                                        : 0.0;
            auto pdlpResidual = [&](const mipx::LpProblem& model,
                                    std::span<const mipx::Real> point) {
                return lp_mode == LpMode::Pdlp
                           ? mipx::pdlpRowResidual(model, point, pdlp_options.optimality_norm,
                                                   loaded_bound_norm)
                           : 0.0;
            };
            // One solve of `model` on the chosen backend; a negative limit is none.
            auto solveLp = [&](const mipx::LpProblem& model, double seconds) {
                LpRun run;
                if (lp_mode == LpMode::Barrier) {
                    mipx::BarrierSolver solver;
                    mipx::BarrierOptions bopts = barrier_options;
                    bopts.verbose = verbose;
                    bopts.threads = std::max(1, num_threads);
                    bopts.max_solve_seconds = seconds;  // #275
                    solver.setOptions(bopts);
                    solver.load(model);
                    run.result = solver.solve();
                    run.primals = solver.getPrimalValues();
                    if (lp_folding_crossover) {
                        run.reduced_costs = solver.getReducedCosts();
                    }
                    run.used_gpu = solver.usedGpu();
                    run.error = solver.lastError();
                    return run;
                }
                if (lp_mode == LpMode::Pdlp) {
                    mipx::PdlpSolver solver;
                    auto popts = pdlp_options;
                    popts.verbose = verbose;
                    popts.legacy_simplex = legacy_lp_defaults;
                    popts.use_gpu = barrier_gpu;
                    popts.gpu_min_rows = barrier_gpu_min_rows;
                    popts.gpu_min_nnz = barrier_gpu_min_nnz;
                    popts.max_solve_seconds = seconds;
                    popts.bound_norm_limit = loaded_bound_norm;
                    solver.setOptions(popts);
                    solver.load(model);
                    run.result = solver.solve();
                    run.primals = solver.getPrimalValues();
                    if (lp_folding_crossover) {
                        run.reduced_costs = solver.getReducedCosts();
                    }
                    run.used_gpu = solver.usedGpu();
                    return run;
                }
                mipx::DualSimplexSolver solver;
                solver.setVerbose(verbose);
                mipx::DualSimplexOptions dopts = legacy_lp_defaults
                                                     ? mipx::DualSimplexOptions::legacy()
                                                     : mipx::DualSimplexOptions{};
                dopts.enable_idiot_crash = dual_idiot_crash;
                dopts.triangular_crash = dual_triangular_crash;
                if (dual_primal_devex_override >= 0) {
                    dopts.enable_primal_devex = dual_primal_devex_override != 0;
                }
                setIfGiven(dopts.box_phase1, dual_box_phase1);
                if (!std::isnan(dual_box_perturbation_scale)) {
                    dopts.box_phase1_cost_perturbation_scale = dual_box_perturbation_scale;
                }
                if (dual_pricing) {
                    dopts.pricing = *dual_pricing;
                }
                if (dual_dse_fallback) {
                    dopts.dse_fallback_rule = *dual_dse_fallback;
                }
                dopts.devex_highs_update = dual_highs_devex_update;
                dopts.devex_highs_framework = dual_highs_devex_framework;
                if (dual_scaling) {
                    dopts.scaling_strategy = *dual_scaling;
                }
                if (dual_bfrt) {
                    dopts.enable_bfrt = *dual_bfrt == 1;
                    if (*dual_bfrt == 0) {
                        dopts.enable_auto_bfrt_wide = false;
                    }
                }
                if (dual_adaptive_bfrt) {
                    dopts.enable_adaptive_bfrt = *dual_adaptive_bfrt;
                }
                setIfGiven(dopts.bfrt_sparse_flip_update, dual_sparse_flip_update);
                if (dual_lu_update_limit != std::numeric_limits<mipx::Int>::min()) {
                    dopts.lu_update_limit = dual_lu_update_limit;
                }
                setIfGiven(dopts.lu_forrest_tomlin, dual_lu_forrest_tomlin);
                if (!std::isnan(dual_lu_ft_drop_tolerance)) {
                    dopts.lu_ft_drop_tolerance = dual_lu_ft_drop_tolerance;
                }
                setIfGiven(dopts.lu_dense_switch_density, dual_lu_dense_switch_density);
                setIfGiven(dopts.lu_singleton_prepass, dual_lu_singleton_prepass);
                setIfGiven(dopts.lu_batched_bucket_moves, dual_lu_batched_bucket_moves);
                setIfGiven(dopts.lu_fast_setup, dual_lu_fast_setup);
                setIfGiven(dopts.lu_skip_empty_buckets, dual_lu_skip_empty_buckets);
                setIfGiven(dopts.lu_threshold_pivot_search, dual_lu_threshold_pivot_search);
                setIfGiven(dopts.lu_logical_first, dual_lu_logical_first);
                setIfGiven(dopts.lu_work_refactor_ratio, dual_lu_work_refactor_ratio);
                dopts.force_dense_pivot_row = dual_dense_row_price;
                dopts.row_price_actual_work = dual_row_price_actual_work;
                dopts.actual_work_counter = dual_path_stats;
                dopts.actual_work_times = dual_work_times;
                setIfGiven(dopts.row_price_nonbasic_only, dual_row_price_nonbasic);
                setIfGiven(dopts.retain_dse_weights, dual_retain_dse_weights);
                setIfGiven(dopts.devex_stall_dse_switch_pivots, dual_devex_stall_switch);
                setIfGiven(dopts.dse_exact_pivot_weight, dual_dse_exact_pivot_weight);
                setIfGiven(dopts.final_dual_tolerance, dual_final_dual_tol);
                setIfGiven(dopts.final_primal_tolerance, dual_final_primal_tol);
                if (lazy_rows || sifting) {
                    // Warm re-solves after rows are added need kept and exact
                    // weights (#630); sifting was measured with them (#615).
                    dopts.retain_dse_weights = true;
                    dopts.dse_exact_pivot_weight = true;
                    if (!dual_dse_fallback) {
                        dopts.dse_fallback_rule = mipx::DseFallbackRule::HiGHS;
                    }
                }
                dopts.chuzr_division_free = dual_chuzr_division_free;
                setIfGiven(dopts.fused_update_passes, dual_fused_update_passes);
                setIfGiven(dopts.fused_chuzc, dual_fused_chuzc);
                for (const auto& assignment : dual_option_assignments) {
                    // Checked when parsed, so this cannot fail.
                    (void)mipx::setDualSimplexOption(dopts, assignment);
                }
                if (seconds >= 0.0) {
                    dopts.max_solve_seconds = seconds;
                }
                solver.setOptions(dopts);
                // The counts addCounts covers are summed over lazy rows' or
                // sifting's solves; the rest are the last solve's, the crash's
                // the first's.
                auto afterSolve = [&](const mipx::DualSimplexSolver& s) {
                    LpRun counts;
                    readCounts(counts, s);
                    if (run.inner_solves++ > 0) {
                        addCounts(counts, run);
                    }
                    run.row_price = counts.row_price;
                    run.actual_work = counts.actual_work;
                    run.dse_fallbacks = counts.dse_fallbacks;
                    run.chuzr = counts.chuzr;
                    run.degeneracy = counts.degeneracy;
                    run.infeasible_at_final_tol = counts.infeasible_at_final_tol;
                    if (run.inner_solves == 1) {
                        run.basis_start = counts.basis_start;
                    }
                    run.refactor_causes = counts.refactor_causes;
                    run.refactors = counts.refactors;
                };
                if (split_now && lazy_rows) {
                    mipx::LazyRowsOptions lazy_options;
                    lazy_options.after_solve = afterSolve;
                    auto lazy = mipx::solveLazyRows(model, solver, lazy_options);
                    run.result = lazy.result;
                    run.primals = std::move(lazy.primals);
                    run.lazy = lazy.stats;
                    if (lp_folding_crossover) {
                        // Lazy rows' solver keeps every column, so these are
                        // the model's: a row left out has no dual.
                        run.reduced_costs = solver.getReducedCosts();
                    }
                } else if (split_now) {
                    mipx::SiftingOptions sift_options;
                    sift_options.give_up_column_share = sifting_give_up_share;
                    sift_options.give_up_iterations_per_row = sifting_give_up_iters;
                    sift_options.after_solve = afterSolve;
                    if (sifting_trace) {
                        sift_options.after_round = [&](const mipx::SiftingRound& r) {
                            std::fflush(stdout);
                            log.log(
                                "Sifting round %d%s: %d columns, %d price out, %d "
                                "iterations, %.4fs\n",
                                static_cast<int>(r.round), r.phase1 ? " (phase 1)" : "",
                                static_cast<int>(r.set_columns), static_cast<int>(r.priced_out),
                                static_cast<int>(r.iterations), r.seconds);
                        };
                    }
                    auto sift = mipx::solveSifting(model, solver, sift_options);
                    run.result = sift.result;
                    run.primals = std::move(sift.primals);
                    // The restricted LP's are not the model's.
                    run.reduced_costs = std::move(sift.reduced_costs);
                    run.sift = sift.stats;
                } else {
                    solver.load(model);
                    run.result = solver.solve();
                    run.primals = solver.getPrimalValues();
                    readCounts(run, solver);
                    if (lp_folding_crossover) {
                        run.reduced_costs = solver.getReducedCosts();
                    }
                }
                return run;
            };

            auto t0 = std::chrono::steady_clock::now();
            auto secondsSince = [](std::chrono::steady_clock::time_point start) {
                return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                    .count();
            };
            const bool fold_lp =
                lp_folding.value_or(lp_mode == LpMode::Dual && !legacy_lp_defaults);
            std::optional<mipx::LpFold> fold;
            if (fold_lp) {
                fold = mipx::foldLp(working);
                const double fold_seconds = secondsSince(t0);
                if (fold) {
                    log.log("Folding: %d rows, %d cols, %d nonzeros, %.4fs\n\n",
                            fold->problem.num_rows, fold->problem.num_cols,
                            fold->problem.matrix.numNonzeros(), fold_seconds);
                } else {
                    log.log("Folding: none, %.4fs\n\n", fold_seconds);
                }
            }
            const double first_limit = fold_lp && time_limit >= 0.0
                                           ? std::max(0.0, time_limit - secondsSince(t0))
                                           : time_limit;
            LpRun run = solveLp(fold ? fold->problem : working, first_limit);
            bool resolved = run.inner_solves > 1;

            // Solve `model` in place of `run` in the time left, adding `run`'s
            // counts. Out of time, `run` keeps its counts and is a TimeLimit.
            auto solveAgain = [&](const mipx::LpProblem& model) {
                const double time_left = time_limit >= 0.0 ? time_limit - secondsSince(t0) : -1.0;
                if (time_limit >= 0.0 && time_left <= 0.0) {
                    run.result.status = mipx::Status::TimeLimit;
                    return;
                }
                split_now = false;
                const LpRun earlier = std::move(run);
                run = solveLp(model, time_left);
                resolved = true;
                run.result.iterations += earlier.result.iterations;
                run.result.work_units += earlier.result.work_units;
                addCounts(run, earlier);
            };

            // From the lifted point and reduced costs to a basis of the
            // unfolded LP in the time left (#654). Its optimum replaces the
            // lifted point; on anything else the lifted point, already
            // checked, stands. The clean-up runs on PDLP's crossover options
            // (the defaults with the warm box pass off and Auto scaling,
            // unrounded), not on the --dual-* flags, and its pivots and work
            // count in the iterations and work units, not in the pivot and
            // refactor lines.
            auto crossOver = [&] {
                std::fflush(stdout);
                if (run.reduced_costs.size() != static_cast<std::size_t>(fold->problem.num_cols)) {
                    log.log("Crossover: no reduced costs; the lifted point stands\n\n");
                    return;
                }
                const double time_left =
                    time_limit >= 0.0 ? std::max(0.0, time_limit - secondsSince(t0)) : -1.0;
                mipx::DualSimplexSolver simplex;
                auto simplex_options = legacy_lp_defaults ? mipx::DualSimplexOptions::legacy()
                                                          : mipx::DualSimplexOptions{};
                // As the barrier's and PDLP's crossover: the warm box pass (on
                // since #774) was not measured on a crossover basis, nor was
                // power-of-two Ruiz scaling (#786), nor the final primal
                // tolerance (#695), and the work trigger's longer refactor
                // window lost on the barrier's (#839).
                simplex_options.warm_box_phase1 = false;
                simplex_options.lu_work_refactor_ratio = 0.0;
                simplex_options.final_primal_tolerance = 0.0;
                simplex_options.scaling_strategy = mipx::ScalingStrategy::Auto;
                simplex_options.scaling_round_pow2 = false;
                simplex.setOptions(simplex_options);
                simplex.setVerbose(false);
                const auto cleanup = mipx::crossoverLifted(
                    working, run.primals, fold->liftReducedCosts(run.reduced_costs), simplex,
                    mipx::Deadline::after(time_left));
                run.result.iterations += cleanup.iterations;
                run.result.work_units += cleanup.work_units;
                if (cleanup.status == mipx::Status::Optimal) {
                    run.primals = simplex.getPrimalValues();
                    run.result.objective = cleanup.objective;
                    const auto starts = simplex.basisStartStats();
                    log.log(
                        "Crossover: optimal basis in %d iterations%s\n\n",
                        static_cast<int>(cleanup.iterations),
                        starts.cold_start || starts.singular_recovery ? ", from a cold start" : "");
                } else {
                    const bool limit = cleanup.status == mipx::Status::TimeLimit ||
                                       cleanup.status == mipx::Status::IterLimit;
                    log.log("Crossover: %s; the lifted point stands\n\n",
                            limit ? "stopped on a limit" : "no optimal basis");
                }
            };

            if (run.lazy) {
                // Before any solve below replaces `run`.
                const auto& ls = *run.lazy;
                const bool cut = run.result.status == mipx::Status::TimeLimit ||
                                 run.result.status == mipx::Status::IterLimit;
                const char* outcome = cut ? "stopped on a limit"
                                      : ls.outcome == mipx::LazyRowsStats::Outcome::Rounds
                                          ? "rounds"
                                      : ls.outcome == mipx::LazyRowsStats::Outcome::TooFewOmitted
                                          ? "too few rows left out, solved in full"
                                          : "solved in full";
                std::fflush(stdout);
                log.log(
                    "Lazy rows: %d of %d rows at first, %d added in %d rounds (%d unbounded); "
                    "%s; %.4fs to choose them\n\n",
                    static_cast<int>(ls.initial_rows),
                    fold ? fold->problem.num_rows : working.num_rows,
                    static_cast<int>(ls.rows_added), static_cast<int>(ls.rounds),
                    static_cast<int>(ls.unbounded_rounds), outcome, ls.detect_seconds);
            }
            if (run.sift) {
                // Before any solve below replaces `run`.
                const auto& ss = *run.sift;
                const bool cut = run.result.status == mipx::Status::TimeLimit ||
                                 run.result.status == mipx::Status::IterLimit;
                const char* outcome = cut ? "stopped on a limit"
                                      : ss.outcome == mipx::SiftingStats::Outcome::Rounds ? "rounds"
                                      : ss.outcome == mipx::SiftingStats::Outcome::GaveUp
                                          ? "gave up, solved in full"
                                          : "solved in full";
                std::fflush(stdout);
                log.log(
                    "Sifting: %d of %d columns at first, %d added, %d dropped, at most %d, %d at "
                    "the end; %d rounds (%d in phase 1), %d upper bounds put back; %s\n\n",
                    static_cast<int>(ss.initial_columns),
                    fold ? fold->problem.num_cols : working.num_cols,
                    static_cast<int>(ss.columns_added), static_cast<int>(ss.columns_dropped),
                    static_cast<int>(ss.max_columns), static_cast<int>(ss.final_columns),
                    static_cast<int>(ss.rounds), static_cast<int>(ss.phase1_rounds),
                    static_cast<int>(ss.upper_bounds_restored), outcome);
            }

            // The folded LP's verdict is the LP's own, but for tolerances: only
            // a lifted point that holds the unfolded LP is taken (PDLP's, whose
            // tolerance is relative, may miss by what it misses the folded LP
            // by, within its tolerance: a folded row counts once in the L2
            // norm, the rows it stands for once each, #813), and any other
            // verdict than a time limit comes from the unfolded LP. The lifted
            // point has no basis, which nothing below needs (#612).
            if (fold && run.result.status == mipx::Status::Optimal) {
                auto lifted = fold->lift(run.primals);
                const mipx::Real lifted_miss = mipx::pointHoldsModel(working, lifted)
                                                   ? 0.0
                                                   : mipx::pointViolation(working, lifted);
                const mipx::Real folded_miss =
                    lifted_miss > 0.0 ? mipx::pointViolation(fold->problem, run.primals) : 0.0;
                const bool point_holds = lifted_miss == 0.0 || (lp_mode == LpMode::Pdlp &&
                                                                lifted_miss <= folded_miss + 1e-6);
                const mipx::Real residual = pdlpResidual(working, lifted);
                if (point_holds && residual <= pdlp_options.primal_tol) {
                    run.primals = std::move(lifted);
                    if (lp_folding_crossover) {
                        crossOver();
                    }
                } else {
                    std::fflush(stdout);
                    if (!point_holds) {
                        log.log(
                            "Lifted point misses the unfolded model by %.3g (the folded point its "
                            "model by %.3g); solving again without folding\n",
                            lifted_miss, folded_miss);
                    } else {
                        log.log(
                            "Lifted point's row residual in the unfolded model is %.3g, over "
                            "PDLP's tolerance of %.3g; solving again without folding\n",
                            residual, pdlp_options.primal_tol);
                    }
                    solveAgain(working);
                }
            } else if (fold && run.result.status != mipx::Status::TimeLimit) {
                std::fflush(stdout);
                log.log("The folded model has no optimum; solving again without folding\n");
                solveAgain(working);
            }

            // Presolve holds its reductions to its own tolerances, so the
            // postsolved point can miss the model as loaded (#244). Check it
            // there, as the MIP path does (#257). A backend's Optimal holds
            // rows only to its own tolerance, which can be looser than the
            // check's 1e-6 (PDLP's is relative), and solving again without
            // presolve would give a point no better. So only a miss presolve
            // added, past the reduced point's own by more than 1e-6, sends the
            // model to be solved again without presolve in the time left; that
            // answer stands as it would with --no-presolve.
            double obj = run.result.objective;
            // The optimum in the model as loaded, for --write-solution: the
            // postsolved point when it is taken, else the run's own, which a
            // solve of `lp` (no presolve, or presolve's miss) leaves there.
            std::vector<mipx::Real> loaded_point;
            bool point_postsolved = false;
            if (did_presolve && run.result.status == mipx::Status::Optimal) {
                auto postsolved = presolver.postsolve(run.primals);
                const mipx::Real loaded_miss = mipx::pointHoldsModel(lp, postsolved)
                                                   ? 0.0
                                                   : mipx::pointViolation(lp, postsolved);
                const mipx::Real reduced_miss =
                    loaded_miss > 0.0 ? mipx::pointViolation(working, run.primals) : 0.0;
                // The reduced point holds PDLP's tolerance, lifted or not, but
                // the residual can still fail here: the rows presolve dropped
                // count in its norm too, and postsolve adds its own rounding
                // (#813).
                const bool point_holds = loaded_miss <= reduced_miss + 1e-6;
                const mipx::Real residual = pdlpResidual(lp, postsolved);
                if (point_holds && residual <= pdlp_options.primal_tol) {
                    obj = lp.obj_offset;
                    for (mipx::Index j = 0; j < lp.num_cols; ++j) {
                        obj += lp.obj[j] * postsolved[j];
                    }
                    loaded_point = std::move(postsolved);
                    point_postsolved = true;
                } else {
                    std::fflush(stdout);
                    if (!point_holds) {
                        log.log(
                            "Postsolved point misses the model as loaded by %.3g (the presolved "
                            "point its model by %.3g); solving again without presolve\n",
                            loaded_miss, reduced_miss);
                    } else {
                        log.log(
                            "Postsolved point's row residual in the model as loaded is %.3g, over "
                            "PDLP's tolerance of %.3g; solving again without presolve\n",
                            residual, pdlp_options.primal_tol);
                    }
                    solveAgain(lp);
                    obj = run.result.objective;
                }
            } else if (did_presolve && run.result.status == mipx::Status::Infeasible &&
                       run.infeasible_at_final_tol) {
                // Only the final primal tolerance refutes the presolved LP
                // (#695), by about 1e-7 or less, which presolve's rounding of
                // its sides can be all of: the model as loaded decides.
                std::fflush(stdout);
                log.log(
                    "The presolved model is infeasible only past the primal tolerance; solving "
                    "again without presolve\n");
                solveAgain(lp);
                obj = run.result.objective;
            }
            if (!point_postsolved && run.result.status == mipx::Status::Optimal) {
                loaded_point = run.primals;
            }
            const mipx::LpResult& result = run.result;
            const double solve_seconds = secondsSince(t0);

            if (lp_mode == LpMode::Barrier && (verbose || print_backend)) {
                log.log("Barrier backend: %s\n", run.used_gpu ? "GPU" : "CPU");
            }
            if (lp_mode == LpMode::Pdlp && (verbose || print_backend)) {
                log.log("PDLP backend: %s\n", run.used_gpu ? "GPU" : "CPU");
            }
            if (run.row_price && verbose) {
                // Which pivot-row kernel ran, over every solve above, so a
                // --dual-dense-row-price benchmark can confirm it got the
                // dense one (#178). Fill-in fallbacks are among the dense.
                const auto& rps = *run.row_price;
                std::fflush(stdout);  // the solver's printf log comes first
                log.log("Row price: %d sparse, %d dense (%d after a fill-in fallback)\n",
                        static_cast<int>(rps.sparse_assemblies),
                        static_cast<int>(rps.dense_assemblies),
                        static_cast<int>(rps.fill_in_fallbacks));
            }
            if (run.dse_fallbacks && verbose) {
                // The cost check reads work units, so a benchmark of
                // --dual-row-price-actual-work compares these (#379).
                log.log(
                    "DSE fallbacks: %d on cost, %d on degeneracy, %d on density, %d on "
                    "weight error; %d back to DSE on a Devex stall\n",
                    static_cast<int>(run.dse_fallbacks->cost),
                    static_cast<int>(run.dse_fallbacks->degenerate),
                    static_cast<int>(run.dse_fallbacks->density),
                    static_cast<int>(run.dse_fallbacks->weight_error),
                    static_cast<int>(run.dse_fallbacks->devex_stall_switches));
                if (const auto named = reportedDualOptions();
                    named.devex_highs_update || named.devex_highs_framework) {
                    log.log("Devex frameworks: %d\n",
                            static_cast<int>(run.dse_fallbacks->devex_frameworks));
                }
            }
            if (run.degeneracy && verbose) {
                // How much of the solve the primal clean-up after the dual
                // phase took, and how many columns the phase-1 cost shifts
                // moved to get there (#535).
                const auto& ds = *run.degeneracy;
                log.log("Pivots: %d dual, %d primal, %d retry; %d cost-shifted columns\n",
                        static_cast<int>(ds.dual_pivots), static_cast<int>(ds.primal_pivots),
                        static_cast<int>(ds.retry_iterations),
                        static_cast<int>(ds.cost_shifted_columns));
                if (ds.box_phase1_iterations > 0) {
                    log.log("Box phase 1: %d iterations\n",
                            static_cast<int>(ds.box_phase1_iterations));
                }
            }
            if (run.basis_start && verbose &&
                reportedDualOptions().triangular_crash != mipx::TriangularCrash::Off) {
                const auto& bs = *run.basis_start;
                log.log(
                    "Triangular crash: %d rows, %d infeasible, %d blocked, %d pivots; dual "
                    "infeasible columns %d, slack basis %d\n",
                    static_cast<int>(bs.crash_set_rows), static_cast<int>(bs.crash_infeasible_rows),
                    static_cast<int>(bs.crash_blocked_rows), static_cast<int>(bs.crash_pivots),
                    static_cast<int>(bs.crash_dual_infeasible),
                    static_cast<int>(bs.crash_slack_dual_infeasible));
            }
            if (run.refactors && verbose) {
                // How the update window ended (#556).
                const auto& rf = *run.refactors;
                log.log("Refactors: %d; scheduled %d on the update limit, %d on cost, %d on work\n",
                        static_cast<int>(rf.total), static_cast<int>(rf.update_limit),
                        static_cast<int>(rf.update_cost), static_cast<int>(rf.update_work));
            }
            if (dual_path_stats && run.degeneracy && run.refactor_causes && run.dse_fallbacks) {
                // Every path counter, for comparing with HiGHS's analysis
                // (#589). After a re-solve these are the re-solve's own but
                // for the fields the lines above sum.
                const auto& ds = *run.degeneracy;
                const auto& rc = *run.refactor_causes;
                std::fflush(stdout);
                if (resolved) {
                    log.log(
                        "Path: after a re-solve; dual, primal and retry pivots and shifted "
                        "columns are summed, the rest are the re-solve's own\n");
                }
                log.log(
                    "Path dual: pivots %d, primal-degenerate %d, zero dual steps %d (longest "
                    "run %d, %d moved a cost), bound flips %d on %d pivots, longest degenerate "
                    "run (either phase) %d\n",
                    static_cast<int>(ds.dual_pivots), static_cast<int>(ds.dual_degenerate_pivots),
                    static_cast<int>(ds.dual_zero_steps),
                    static_cast<int>(ds.max_dual_zero_step_streak),
                    static_cast<int>(ds.zero_step_cost_shifts), static_cast<int>(ds.bound_flips),
                    static_cast<int>(ds.flip_pivots), static_cast<int>(ds.max_degenerate_streak));
                log.log(
                    "Path CHUZR: full scans %lld, short list scans %lld, lists built %lld, "
                    "rows scanned %lld\n",
                    static_cast<long long>(run.chuzr.full_scans),
                    static_cast<long long>(run.chuzr.short_scans),
                    static_cast<long long>(run.chuzr.list_builds),
                    static_cast<long long>(run.chuzr.rows_scanned));
                log.log("Path primal: pivots %d, degenerate %d; retries %d\n",
                        static_cast<int>(ds.primal_pivots),
                        static_cast<int>(ds.primal_degenerate_pivots),
                        static_cast<int>(ds.retry_iterations));
                log.log(
                    "Path costs: cold-start perturbation %s (last base %.3g, max shift %.3g); "
                    "a cost perturbation first off at iteration %d; removals %d, stall "
                    "perturbations %d, phase-1 shifted columns %d\n",
                    ds.cost_perturbed ? "applied" : "not applied", ds.cost_perturbation_base,
                    ds.max_cost_perturbation, static_cast<int>(ds.first_cost_perturbation_removal),
                    static_cast<int>(ds.cost_perturbation_removals),
                    static_cast<int>(ds.stall_cost_perturbations),
                    static_cast<int>(ds.cost_shifted_columns));
                if (ds.cost_perturbation_degenerate_starts > 0 ||
                    ds.cost_perturbation_leave_removals > 0 ||
                    ds.cost_perturbation_leave_kept > 0) {
                    log.log(
                        "Path costs (#859): degenerate starts %d; leaving columns' perturbation "
                        "off %d, kept %d\n",
                        static_cast<int>(ds.cost_perturbation_degenerate_starts),
                        static_cast<int>(ds.cost_perturbation_leave_removals),
                        static_cast<int>(ds.cost_perturbation_leave_kept));
                }
                log.log(
                    "Path bounds: perturbation activations %d, escalations %d, a priori %d, "
                    "primal stall %d; cleanups %d (budget out %d, rejected %d)\n",
                    static_cast<int>(ds.bound_perturbation_activations),
                    static_cast<int>(ds.bound_perturbation_escalations),
                    static_cast<int>(ds.primal_bound_perturbation_activations),
                    static_cast<int>(ds.primal_stall_perturbation_activations),
                    static_cast<int>(ds.cleanup_phases),
                    static_cast<int>(ds.cleanup_budget_exhausted),
                    static_cast<int>(ds.cleanup_budget_rejected));
                if (ds.final_dual_pricings > 0) {
                    log.log(
                        "Path clean-up: final dual tolerance applied %d times, first at "
                        "iteration %d; budget spent %d times; picked by reach %d\n",
                        static_cast<int>(ds.final_dual_pricings),
                        static_cast<int>(ds.first_final_dual_pricing),
                        static_cast<int>(ds.final_dual_budget_exhausted),
                        static_cast<int>(ds.final_dual_reach_entries));
                }
                if (ds.final_primal_pricings > 0) {
                    log.log(
                        "Path clean-up: final primal tolerance applied %d times; budget spent "
                        "%d times; given up %d times; optimum restored %d times\n",
                        static_cast<int>(ds.final_primal_pricings),
                        static_cast<int>(ds.final_primal_budget_exhausted),
                        static_cast<int>(ds.final_primal_given_up),
                        static_cast<int>(ds.final_primal_restored));
                }
                log.log("Path pricing: first DSE fallback at iteration %d\n",
                        static_cast<int>(run.dse_fallbacks->first_fallback_iteration));
                log.log(
                    "Path refactors: start %d, update limit %d, update cost %d, update work %d, "
                    "growth %d, FT unstable %d, pivot rejected %d, pivot mismatch %d, empty "
                    "ratio test %d, no BFRT group %d, ray guard %d, singular %d, singular "
                    "backtrack %d, degenerate stall %d, BFRT high flip %d, stall restart %d, cold "
                    "restore %d, unscaled cleanup %d, edits %d\n",
                    static_cast<int>(rc.start), static_cast<int>(rc.update_limit),
                    static_cast<int>(rc.update_cost), static_cast<int>(rc.update_work),
                    static_cast<int>(rc.growth), static_cast<int>(rc.ft_unstable),
                    static_cast<int>(rc.pivot_rejected), static_cast<int>(rc.pivot_mismatch),
                    static_cast<int>(rc.empty_ratio_test), static_cast<int>(rc.no_bfrt_group),
                    static_cast<int>(rc.ray_guard), static_cast<int>(rc.singular_recovery),
                    static_cast<int>(rc.singular_backtrack), static_cast<int>(rc.degenerate_stall),
                    static_cast<int>(rc.bfrt_high_flip), static_cast<int>(rc.stall_restart),
                    static_cast<int>(rc.cold_restore), static_cast<int>(rc.unscaled_cleanup),
                    static_cast<int>(rc.edits));
            }
            if (dual_path_stats && run.actual_work) {
                // The second work counter (#622), re-solve included: beside
                // Work units, which the solver's rules read. A unit is 1e6
                // ticks in either; here a tick is an entry visited.
                const auto& aw = *run.actual_work;
                std::fflush(stdout);
                log.log("Actual work: %.6f units\n", aw.units());
                for (std::size_t p = 0; p < aw.phase.size(); ++p) {
                    const auto& e = aw.phase[p];
                    log.log("Actual work %s: loops %.6f, LU %.6f, seconds %.6f\n",
                            mipx::DualSimplexSolver::ActualWorkStats::name(p),
                            static_cast<double>(e.loops) * 1e-6, static_cast<double>(e.lu) * 1e-6,
                            e.seconds);
                }
            }

            std::fflush(stdout);  // flush LP solver's printf output before Logger write()
            log.log("\n");
            const char* status_text = "Error";
            switch (result.status) {
                case mipx::Status::Optimal:
                    status_text = "Optimal";
                    log.log("Optimal: %.10e (%d iterations)\n", obj, result.iterations);
                    break;
                case mipx::Status::Infeasible:
                    status_text = "Infeasible";
                    log.log("Status: Infeasible\n");
                    break;
                case mipx::Status::Unbounded:
                    status_text = "Unbounded";
                    log.log("Status: Unbounded\n");
                    break;
                case mipx::Status::IterLimit:
                    status_text = "Iteration limit";
                    log.log("Status: Iteration limit\n");
                    break;
                case mipx::Status::TimeLimit:
                    status_text = "Time limit";
                    log.log("Status: Time limit\n");
                    break;
                default:
                    status_text = "Error";
                    log.log("Status: Error\n");
                    if (!run.error.empty()) {
                        log.log("Error detail: %s\n", run.error.c_str());
                    }
                    break;
            }
            // Stable summary lines consumed by benchmark scripts.
            log.log("Status: %s\n", status_text);
            // Only an optimal result carries a primal point to report. On any
            // other exit result.objective is the solver's working value (for
            // the dual simplex, a dual objective in presolved space), which
            // reads like a result and is not one (#206).
            if (result.status == mipx::Status::Optimal) {
                log.log("Objective: %.10e\n", obj);
            } else {
                log.log("Objective: none\n");
            }
            log.log("Iterations: %d\n", result.iterations);
            log.log("Work units: %.2f\n", result.work_units);
            log.log("Time: %.2fs\n", solve_seconds);
            if (!solution_file.empty()) {
                const bool optimal = result.status == mipx::Status::Optimal;
                const bool has_point =
                    optimal && loaded_point.size() == static_cast<std::size_t>(lp.num_cols);
                if (optimal && !has_point) {
                    // An optimum always carries a point of the loaded model;
                    // a file saying Optimal with no columns would mislead.
                    std::fprintf(stderr,
                                 "Error: the optimum has %zu values for %d columns; no "
                                 "solution written\n",
                                 loaded_point.size(), static_cast<int>(lp.num_cols));
                    return 1;
                }
                if (!writeSolution(solution_file, status_text,
                                   optimal ? std::optional<double>(obj) : std::nullopt, lp,
                                   has_point ? &loaded_point : nullptr)) {
                    std::fprintf(stderr, "Error: cannot write the solution to %s\n",
                                 solution_file.c_str());
                    return 1;
                }
            }
        }

    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }

    return 0;
}
