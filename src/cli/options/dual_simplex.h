#pragma once

#include "../option.h"
#include "mipx/dual_simplex_option_names.h"
#include "presolve.h"

#include <cmath>

namespace mipx::cli {

/// They go to an LP solve. A MIP takes the three the title names, by hand
/// (solve_mip.cpp).
struct DualSimplexGroup : OptionGroup {
    DualSimplexGroup()
        : OptionGroup(
              "Dual simplex (LPs; on a MIP only --dual-option, --dual-retain-dse-weights and "
              "--dual-devex-stall-switch)") {}

    /// The NAME=VALUE of each --dual-option (#779), checked, for
    /// setDualSimplexOption(): in order, over every other option.
    std::vector<std::string> dual_option_assignments;
    Action dual_option{*this,
                       {"--dual-option",
                        "Set a DualSimplexOptions field by its name, after every other --dual "
                        "option. Repeatable"},
                       "NAME=VALUE",
                       [this](Words words) -> std::expected<void, Refusal> {
                           DualSimplexOptions check;
                           if (auto set = setDualSimplexOption(check, words[0]); !set) {
                               return std::unexpected(Refusal{set.error()});
                           }
                           dual_option_assignments.emplace_back(words[0]);
                           return {};
                       }};
    /// Set the fields of `target` that --dual-option names.
    void assignTo(DualSimplexOptions& target) const {
        for (const auto& assignment : dual_option_assignments) {
            // Checked when parsed, so this cannot fail.
            (void)setDualSimplexOption(target, assignment);
        }
    }
    Option<PricingStrategy> dual_pricing{
        *this,
        {"--dual-pricing", "Row pricing: auto is dual steepest edge with a fallback to Devex"},
        choice<PricingStrategy>({{"auto", PricingStrategy::Auto},
                                 {"dse", PricingStrategy::SteepestEdge},
                                 {"devex", PricingStrategy::Devex}}),
        &DualSimplexOptions::pricing};
    Option<DseFallbackRule> dual_dse_fallback{
        *this,
        {"--dual-dse-fallback",
         "When auto pricing falls back: by the share of work steepest edge takes, or by "
         "HiGHS's density and weight-error rule"},
        choice<DseFallbackRule>(
            {{"cost", DseFallbackRule::Cost}, {"highs", DseFallbackRule::HiGHS}}),
        &DualSimplexOptions::dse_fallback_rule};
    Option<Int> dual_devex_stall_switch{
        *this,
        {"--dual-devex-stall-switch",
         "Under auto pricing, return to steepest edge after N pivots on Devex. Negative is "
         "never"},
        Reader<Int>{"N",
                    [](const std::string& name, Words words) -> std::expected<Int, Refusal> {
                        char* end = nullptr;
                        const long pivots = std::strtol(words[0], &end, 10);
                        if (end == words[0] || *end != '\0' || pivots < -1 ||
                            pivots > std::numeric_limits<Int>::max()) {
                            return std::unexpected(
                                Refusal{fillIn("Invalid {name} value: {value} (expected -1 for the "
                                               "default, 0 for off or a pivot count)",
                                               name, words[0])});
                        }
                        return static_cast<Int>(pivots);
                    }},
        &DualSimplexOptions::devex_stall_dse_switch_pivots};
    Option<bool> dual_retain_dse_weights{
        *this,
        {"--dual-[no-]retain-dse-weights",
         "Keep the steepest edge weights across refactorizations and warm starts",
         lpAndMip(DualSimplexOptions{}.retain_dse_weights,
                  DualSimplexOptions::mip().retain_dse_weights)},
        &DualSimplexOptions::retain_dse_weights};
    Option<bool> dual_dse_exact_pivot_weight{
        *this,
        {"--dual-[no-]dse-exact-pivot-weight",
         "Compute the leaving row's steepest edge weight exactly"},
        &DualSimplexOptions::dse_exact_pivot_weight};
    Option<bool> dual_highs_devex_update{
        *this,
        {"--dual-highs-devex-update", "HiGHS's update of the Devex weights"},
        &DualSimplexOptions::devex_highs_update};
    Option<bool> dual_highs_devex_framework{
        *this,
        {"--dual-highs-devex-framework",
         "Reset the Devex framework when a weight is far off, as HiGHS, not every 200 pivots"},
        &DualSimplexOptions::devex_highs_framework};
    Option<ScalingStrategy> dual_scaling{
        *this,
        {"--dual-scaling", "Scaling of the LP"},
        choice<ScalingStrategy>({{"auto", ScalingStrategy::Auto},
                                 {"equilibration", ScalingStrategy::Equilibration},
                                 {"geomean", ScalingStrategy::GeometricMean},
                                 {"ruiz", ScalingStrategy::Ruiz},
                                 {"pow2", ScalingStrategy::Pow2Equilibration}}),
        &DualSimplexOptions::scaling_strategy};
    Option<bool> dual_box_phase1{
        *this,
        {"--dual-[no-]box-phase1",
         "On a cold start that is dual infeasible, first solve the LP with every bound boxed"},
        &DualSimplexOptions::box_phase1};
    Option<Real> dual_box_perturbation_scale{
        *this,
        {"--dual-box-perturbation-scale", "Scale of the cost perturbation in --dual-box-phase1"},
        lenientNumber("S"),
        [](const DualSimplexOptions& dual) { return dual.box_phase1_cost_perturbation_scale; },
        [](DualSimplexOptions& dual, Real scale) {
            if (!std::isnan(scale)) {
                dual.box_phase1_cost_perturbation_scale = scale;
            }
        }};
    Option<TriangularCrash> dual_triangular_crash{
        *this,
        {"--dual-triangular-crash",
         "Start from a triangular basis over disjoint rows (gub) or rows that form a network"},
        choice<TriangularCrash>({{"off", TriangularCrash::Off},
                                 {"gub", TriangularCrash::Gub},
                                 {"network", TriangularCrash::Network}},
                                {"Unknown triangular crash: {value}"}),
        &DualSimplexOptions::triangular_crash};
    Option<bool> dual_idiot_crash{
        *this,
        {"--dual-[no-]idiot-crash", "Flip bounds by a heuristic before the first pivot"},
        &DualSimplexOptions::enable_idiot_crash};
    Option<bool> dual_primal_devex{
        *this,
        {"--dual-[no-]primal-devex", "Devex pricing in the primal pivots"},
        &DualSimplexOptions::enable_primal_devex};
    enum class BoundFlips { On, Off, WideOnly };
    Option<BoundFlips> dual_bfrt{*this,
                                 {"--dual-[no-]bfrt", "Bound flips in the ratio test",
                                  showValue(DualSimplexOptions{}.bfrtEnabled())},
                                 BySpelling<BoundFlips>{{BoundFlips::On, BoundFlips::Off}},
                                 kUnset,
                                 [](DualSimplexOptions& dual, BoundFlips flips) {
                                     dual.enable_bfrt = flips == BoundFlips::On;
                                     if (flips == BoundFlips::Off) {
                                         dual.enable_auto_bfrt_wide = false;
                                     }
                                 }};
    Action dual_bfrt_wide_only{
        *this,
        {"--dual-bfrt-wide-only",
         "Bound flips on LPs with many more columns than rows only. Needs --dual-adaptive-bfrt "
         "under auto pricing",
         "off"},
        [this] { dual_bfrt.set(BoundFlips::WideOnly); }};
    Option<bool> dual_adaptive_bfrt{
        *this,
        {"--dual-[no-]adaptive-bfrt",
         "Hold bound flips back until the primal infeasibility is high or stalls"},
        &DualSimplexOptions::adaptiveBfrtEnabled,
        &DualSimplexOptions::enable_adaptive_bfrt};
    Option<bool> dual_sparse_flip_update{
        *this,
        {"--dual-[no-]sparse-flip-update",
         "Update the basic solution after bound flips with one sparse solve"},
        &DualSimplexOptions::bfrt_sparse_flip_update};
    Option<bool> dual_lu_forrest_tomlin{
        *this,
        {"--dual-lu-update", "Basis update: product form or Forrest-Tomlin"},
        choice<bool>({{"pf", false}, {"ft", true}}),
        &DualSimplexOptions::lu_forrest_tomlin};
    Option<Int> dual_lu_update_limit{
        *this,
        {"--dual-lu-update-limit", "Basis updates before a refactorization. 0 is automatic"},
        lenientInteger("N"),
        [](const DualSimplexOptions& dual) { return dual.lu_update_limit; },
        [](DualSimplexOptions& dual, Int limit) {
            if (limit != std::numeric_limits<Int>::min()) {
                dual.lu_update_limit = limit;
            }
        }};
    Option<Real> dual_lu_work_refactor_ratio{
        *this,
        {"--dual-lu-work-refactor",
         "Refactorize once the updates' solve work reaches R times the factors'. 0 turns it "
         "off, negative is the solver's choice"},
        lenientNumber("R"),
        &DualSimplexOptions::lu_work_refactor_ratio};
    Option<Real> dual_lu_ft_drop_tolerance{
        *this,
        {"--dual-lu-ft-drop-tol",
         "Drop entries below T from product form updates. 0 is the built-in tolerance"},
        lenientNumber("T"),
        [](const DualSimplexOptions& dual) { return dual.lu_ft_drop_tolerance; },
        [](DualSimplexOptions& dual, Real tolerance) {
            if (!std::isnan(tolerance)) {
                dual.lu_ft_drop_tolerance = tolerance;
            }
        }};
    Option<Real> dual_lu_dense_switch_density{
        *this,
        {"--dual-lu-dense-switch",
         "Finish the factorization with a dense kernel from this density on"},
        lenientNumber("D"),
        &DualSimplexOptions::lu_dense_switch_density};
    Option<bool> dual_lu_singleton_prepass{
        *this,
        {"--dual-lu-prepass", "Pivot singletons before the general factorization"},
        onOff(),
        &DualSimplexOptions::lu_singleton_prepass};
    Option<bool> dual_lu_logical_first{
        *this,
        {"--dual-lu-logical-first", "Pivot the basis's unit columns first"},
        onOff(),
        &DualSimplexOptions::lu_logical_first};
    Option<bool> dual_lu_threshold_pivot_search{
        *this,
        {"--dual-lu-threshold-search", "HiGHS's pivot search in factorizations of large bases"},
        onOff(),
        &DualSimplexOptions::lu_threshold_pivot_search};
    /// So the hyper-sparse row price can be measured against it (#178).
    Option<bool> dual_dense_row_price{
        *this,
        {"--dual-dense-row-price", "Compute every pivot row by a dense scan"},
        &DualSimplexOptions::force_dense_pivot_row};
    Option<bool> dual_row_price_nonbasic{
        *this,
        {"--dual-[no-]row-price-nonbasic", "Compute the pivot row over the nonbasic columns only"},
        &DualSimplexOptions::row_price_nonbasic_only};
    Option<Real> dual_final_dual_tol{
        *this,
        {"--dual-final-dual-tol",
         "Hold reduced costs to T at the final clean-up, below 1e-7. 0 turns it off"},
        finalTolerance(),
        &DualSimplexOptions::final_dual_tolerance};
    Option<Real> dual_final_primal_tol{
        *this,
        {"--dual-final-primal-tol",
         "Hold rows and bounds to T at the final clean-up, below 1e-7. 0 turns it off"},
        finalTolerance(),
        &DualSimplexOptions::final_primal_tolerance};
    /// Every path counter, to compare the pivots with HiGHS's (#589).
    Option<bool> dual_path_stats{
        *this,
        {"--dual-path-stats", "Print counters of the pivots after the solve"},
        &DualSimplexOptions::actual_work_counter};
    Option<bool> dual_work_times{
        *this,
        {"--dual-work-times", "--dual-path-stats, with the time of each phase"},
        &DualSimplexOptions::actual_work_times,
        [this](bool on) { dual_path_stats.set(on); }};
    /// foldLp (#612). Not given, it is on for the dual simplex only (#826).
    Option<bool> lp_folding{
        *this,
        {"--[no-]lp-folding", "Merge the rows and columns that colour refinement cannot tell apart",
         "on with the dual simplex, else off"},
        kUnset,
        [this](bool on) {
            if (!on) {
                lp_folding_crossover.set(false);
            }
        }};
    /// crossoverLifted (#654).
    Option<bool> lp_folding_crossover{
        *this,
        {"--lp-folding-crossover", "--lp-folding, then a crossover to a basis of the unfolded LP"},
        false,
        [this](bool on) {
            if (on) {
                lp_folding.set(true);
            }
        }};
    /// solveLazyRows (#617); the dual simplex only, as sifting.
    Option<bool> lazy_rows{
        *this,
        {"--lazy-rows",
         "Leave out rows that look slack, then add the violated ones and solve again"},
        false};
    /// solveSifting (#628).
    Option<bool> sifting{
        *this,
        {"--sifting",
         "Solve over a subset of the columns, then add the best of the rest and solve again"},
        false};
    Option<Real> sifting_give_up_share{
        *this,
        {"--sifting-give-up-share",
         "Give sifting up once it holds this share of the columns. 0 turns the test off"},
        giveUpThreshold(),
        &SiftingOptions::give_up_column_share};
    Option<Real> sifting_give_up_iters{
        *this,
        {"--sifting-give-up-iters",
         "Give sifting up after this many iterations per row. 0 turns the test off"},
        giveUpThreshold(),
        &SiftingOptions::give_up_iterations_per_row};
    Option<bool> sifting_trace{*this, {"--sifting-trace", "Print a line per sifting round"}, false};

private:
    static Reader<Real> finalTolerance() {
        return number(
            "T", [](Real value) { return value >= 0.0 && value < 1e-7; },
            "Invalid {name} value: {value} (expected 0 for off or a tolerance in (0, 1e-7))");
    }
    static Reader<Real> giveUpThreshold() {
        return number(
            "F", [](Real value) { return value >= 0.0; },
            "Invalid {name} value: {value} (expected a number >= 0)");
    }
};

}  // namespace mipx::cli
