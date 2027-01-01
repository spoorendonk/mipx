#pragma once

#include "../option.h"
#include "method.h"
#include "mipx/mip_solver.h"

#include <array>
#include <deque>

namespace mipx::cli {

/// A presolve rule that --presolve-<flag> turns on and --no-presolve-<flag>
/// off (#574). Its default is presolveDefaults()'s.
struct PresolveRule {
    const char* flag;
    bool PresolveOptions::* option;
    const char* text;
    /// Does nothing on a MIP: left out of the rules switched off there.
    bool lp_only = false;
};

inline constexpr auto kPresolveRules = std::to_array<PresolveRule>({
    {"forcing-rows", &PresolveOptions::enable_forcing_rows,
     "Fix the columns of a row that only one point satisfies"},
    {"dual-fixing", &PresolveOptions::enable_dual_fixing,
     "Fix a column at the bound its cost and every row allow"},
    {"coeff-tightening", &PresolveOptions::enable_coefficient_tightening,
     "Tighten the coefficients of integer columns in inequalities"},
    {"integer-row-strengthening", &PresolveOptions::enable_integer_row_strengthening,
     "Round and strengthen inequalities over integer columns (MIP)"},
    {"aggregator", &PresolveOptions::enable_aggregator,
     "Substitute implied-free columns out of equations, with fill-in"},
    {"free-col-substitution", &PresolveOptions::enable_free_col_substitution,
     "Substitute implied-free singleton columns out of their row"},
    {"zero-cost-singletons", &PresolveOptions::enable_zero_cost_singletons,
     "Turn a zero-cost singleton column into its row's slack"},
    {"dominated-columns", &PresolveOptions::enable_dominated_columns,
     "Fix columns by bounds on the row duals (LP)", true},
    {"dependent-equations", &PresolveOptions::enable_dependent_equations,
     "Drop equations that others imply (LP)", true},
    {"dual-implied-equations", &PresolveOptions::enable_dual_implied_equations,
     "Make a two-entry row an equation when an optimum has it tight (LP)", true},
    {"implied-equations", &PresolveOptions::enable_implied_equations,
     "Make a row an equation when its activity allows no slack"},
    {"proven-implied-equations", &PresolveOptions::enable_proven_implied_equations,
     "Limit --presolve-implied-equations to rows proven tight with outward rounding"},
    {"column-gap-implied-equations", &PresolveOptions::enable_column_gap_implied_equations,
     "Limit --presolve-implied-equations to rows whose gap is small in each column's units"},
    {"parallel-cols", &PresolveOptions::enable_parallel_cols,
     "Merge or fix parallel continuous columns"},
    {"parallel-integer-cols", &PresolveOptions::enable_parallel_integer_cols,
     "Merge identical integer columns, and those a whole factor apart (MIP)"},
    {"parallel-row-intersection", &PresolveOptions::enable_parallel_row_intersection,
     "Merge parallel rows into one on the intersection of their sides"},
    {"equation-probing", &PresolveOptions::enable_equation_probing,
     "Probe the binary columns of a single equation (MIP)"},
    {"continuous-equation-probing", &PresolveOptions::enable_continuous_equation_probing,
     "The same, only where the equation's other columns are continuous (MIP)"},
    {"parity-fixing", &PresolveOptions::enable_parity_fixing,
     "Fix and substitute integer columns by equations modulo 2 (MIP)"},
    {"pairwise-dominated-columns", &PresolveOptions::enable_pairwise_dominated_columns,
     "Fix a column that another one dominates"},
    {"covering-dominated-columns", &PresolveOptions::enable_covering_dominated_columns,
     "The same, only where most rows are set covering or partitioning (MIP)"},
    {"late-rounds", &PresolveOptions::enable_late_rounds,
     "Go on past the round limit while rounds still reduce enough (MIP)"},
    {"doubleton-fill-in", &PresolveOptions::enable_doubleton_fill_in,
     "Let a two-entry equation's substitution add entries to rows"},
    {"doubleton-cancellation", &PresolveOptions::enable_doubleton_cancellation,
     "Let a two-entry equation's substitution cancel entries"},
    {"aggregator-cancellation", &PresolveOptions::enable_aggregator_cancellation,
     "Let the aggregator's substitutions cancel entries"},
    {"aggregator-long-pass", &PresolveOptions::enable_aggregator_long_pass,
     "Try more of the aggregator's substitutions, kept if they halve the entries"},
    {"sparsify", &PresolveOptions::enable_sparsify,
     "Add multiples of equations to rows where that cancels entries"},
    {"size-gate", &PresolveOptions::enable_size_gate,
     "Hold the costly rules back until the cheap ones stop reducing"},
    {"skip-bound-only-rounds", &PresolveOptions::skip_bound_only_rounds,
     "Start no new round for tightened bounds alone (LP)", true},
    {"zero-cost-dual-fixing", &PresolveOptions::enable_zero_cost_dual_fixing,
     "Fix a column without cost at its upper bound where no row keeps it from rising"},
    {"extended-dual-fixing", &PresolveOptions::enable_extended_dual_fixing,
     "Dual fixing where the bounds make the locking rows redundant"},
    {"single-equation-dual-fixing", &PresolveOptions::enable_single_equation_dual_fixing,
     "Dual fixing where one equation is the only lock"},
    {"dual-fixing-substitution", &PresolveOptions::enable_dual_fixing_substitution,
     "Replace a column locked by one row with a binary column, x = u + (l - u) z (MIP)"},
    {"dual-fixing-complement", &PresolveOptions::enable_dual_fixing_complement,
     "The same where the binary column relaxes the row, x = l + (u - l) z (MIP)"},
    {"enumeration", &PresolveOptions::enable_enumeration,
     "Propagate every assignment of short binary rows (MIP)"},
    {"enumeration-clique-merging", &PresolveOptions::enumeration_clique_merging,
     "Merge cliques and drop the rows they dominate, with --presolve-enumeration (MIP)"},
    {"probing", &PresolveOptions::enable_probing, "Probe binary columns at 0 and at 1 (MIP)"},
});

/// The default presolve options: PresolveOptions::mip() on a MIP,
/// PresolveOptions::dualSimplex() on an LP the dual simplex solves (#846),
/// PresolveOptions::barrier() on one the barrier solves without its GPU loop
/// (#865), and PresolveOptions' own on any other LP.
inline PresolveOptions presolveDefaults(bool mip, LpMode method, bool barrier_may_use_gpu = false) {
    if (mip) {
        return PresolveOptions::mip();
    }
    switch (method) {
        case LpMode::Dual:
            return PresolveOptions::dualSimplex();
        case LpMode::Barrier:
            if (!barrier_may_use_gpu) {
                return PresolveOptions::barrier();
            }
            break;
        case LpMode::Pdlp:
        case LpMode::Concurrent:
            break;
    }
    return {};
}

/// An LP's setting, and a MIP's where it is another.
inline std::string lpAndMip(bool lp, bool mip) {
    return lp == mip ? showValue(lp) : showValue(lp) + ", " + showValue(mip) + " for a MIP";
}

struct PresolveGroup : OptionGroup {
    PresolveGroup() : OptionGroup("Presolve") {}

    Option<bool> presolve{*this,
                          {"--[no-]presolve", "Presolve reductions"},
                          &MipSolver::getPresolve,
                          &MipSolver::setPresolve};
    /// One option for each of kPresolveRules, in that order.
    std::deque<Option<bool>> rules = makeRules();
    Option<Real> presolve_probing_time{
        *this,
        {"--presolve-probing-time",
         "Time limit of --presolve-probing, in seconds. It stops on a count of its work without "
         "one",
         "none"},
        lenientNumber("S", 0.0),
        kUnset,
        &PresolveOptions::probing_time_limit};
    /// On a MIP only. Measured in #1114, see PresolveOptions::aggregator_fill_refusals.
    Option<Int> presolve_aggregator_refusals{
        *this,
        {"--presolve-aggregator-refusals",
         "Substitutions refused in a row, for adding too many entries, that end a pass of "
         "--presolve-aggregator (MIP). 300 solved more neural network verification models, but "
         "left a larger mean gap on the MIPLIB models it changes",
         showValue(PresolveOptions::mip().aggregator_fill_refusals)},
        lenientInteger("N", 1),
        kUnset};

private:
    std::deque<Option<bool>> makeRules() {
        std::deque<Option<bool>> made;
        const PresolveOptions lp = presolveDefaults(false, LpMode::Dual);
        const PresolveOptions mip = presolveDefaults(true, LpMode::Dual);
        for (const PresolveRule& rule : kPresolveRules) {
            const bool on_lp = lp.*rule.option;
            made.emplace_back(
                *this,
                Doc{std::string("--[no-]presolve-") + rule.flag, rule.text,
                    rule.lp_only ? showValue(on_lp) : lpAndMip(on_lp, mip.*rule.option)},
                kUnset, rule.option);
        }
        return made;
    }
};

}  // namespace mipx::cli
