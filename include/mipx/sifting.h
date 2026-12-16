#pragma once

#include "mipx/dual_simplex.h"
#include "mipx/lp_problem.h"

#include <functional>
#include <vector>

namespace mipx {

/// One round of sifting, for SiftingOptions::after_round.
struct SiftingRound {
    Int round = 0;
    /// Columns in the restricted LP after the round's solve, before any are
    /// added or dropped; artificials not counted.
    Index set_columns = 0;
    /// Simplex iterations of every solve so far.
    Int iterations = 0;
    /// Columns that price out after this solve (0 in a round that re-solves
    /// with upper bounds put back, or that ends phase 1).
    Index priced_out = 0;
    bool phase1 = false;
    double seconds = 0.0;
};

/// Sifting (#615, #628): solve over a subset of the columns, price the rest
/// against the duals, add the best and repeat until none prices out (Bixby,
/// Gregory, Lustig, Marsten and Shanno, Operations Research 40, 1992). Each
/// restricted LP is re-solved from the last basis. For LPs with far more
/// columns than rows, most of which stay nonbasic at a bound: on 8 slow wide
/// MIPLIB relaxations it beat the dual simplex with DSE by 1.5x to 41x on 5,
/// and it lost on wide LPs the dual simplex solves fast, by up to 90x
/// without the give-up guard. Opt-in: nothing chooses it on its own.
struct SiftingOptions {
    /// The start set: the free columns and this many of each row's columns,
    /// the cheapest first.
    Index start_per_row = 3;
    /// A column left out prices out when its reduced cost passes this, in the
    /// model's units, times its largest entry when that is below 1 (as the
    /// dual simplex sees a reduced cost on scaled columns).
    Real dual_tolerance = 1e-7;
    /// Columns added per round: this times the rows at first, doubled every
    /// k_growth_rounds pricing rounds, at most the columns. With fill, a round
    /// that adds any adds that many, the ones that price out first and then
    /// those with the smallest reduced cost.
    Real k_per_row = 1.0;
    Int k_growth_rounds = 3;
    bool fill = true;
    /// Boxed columns enter without their upper bound, which keeps the warm
    /// basis primal feasible; one over it gets it back and the restricted LP
    /// is re-solved. An unbounded restricted LP gets them all back.
    bool lazy_upper_bounds = true;
    /// Over this many times the rows in the set, columns that sat nonbasic at
    /// their bound with a wrong-signed reduced cost for drop_after_rounds
    /// rounds are dropped, the largest reduced cost first, down to that size.
    Real drop_above_per_row = 5.0;
    Int drop_after_rounds = 3;
    /// The give-up guard (#628): when a round would take the set past this
    /// share of the columns, or the iterations of every solve so far pass
    /// this many per row, sifting stops and the full LP is solved from
    /// scratch. 0 turns either off.
    Real give_up_column_share = 0.5;
    Real give_up_iterations_per_row = 50.0;
    /// Pricing rounds before the full LP is solved from scratch.
    Int max_rounds = 1000;
    /// Called after every solve, with the solver: its counters cover one
    /// solve only, so a caller that wants the total reads them here.
    std::function<void(const DualSimplexSolver&)> after_solve;
    /// Called after each round's solve.
    std::function<void(const SiftingRound&)> after_round;
};

struct SiftingStats {
    enum class Outcome {
        /// The rounds gave the answer, or a limit ended them.
        Rounds,
        /// The give-up guard stopped the rounds and the full LP was solved
        /// from scratch.
        GaveUp,
        /// The full LP was solved from scratch for another reason: no column
        /// to leave out, a solve that ended in an error, an unbounded
        /// restricted LP with every bound in place (whose verdict is the full
        /// LP's to give), max_rounds, an infeasibility phase 1 cannot prove,
        /// or a point that misses a row by more than 1e-6.
        FullSolve,
    };
    Outcome outcome = Outcome::Rounds;
    /// Restricted LPs solved, and those of them in phase 1.
    Int rounds = 0;
    Int phase1_rounds = 0;
    /// Columns in the first restricted LP, added later, dropped, the most
    /// at once, and in the last one.
    Index initial_columns = 0;
    Index columns_added = 0;
    Index columns_dropped = 0;
    Index max_columns = 0;
    Index final_columns = 0;
    /// Upper bounds put back (lazy_upper_bounds).
    Index upper_bounds_restored = 0;
};

struct SiftingResult {
    /// The verdict and objective, and the iterations and work units of all
    /// the simplex solves; pricing is not in them.
    LpResult result;
    SiftingStats stats;
    /// Of the full LP, when Optimal, else empty. The basis has an entry per
    /// column and then per row; a column left out is nonbasic at its lower
    /// bound, or its upper one when the lower is infinite (Fixed when they
    /// are equal).
    std::vector<Real> primals;
    std::vector<Real> duals;
    std::vector<Real> reduced_costs;
    std::vector<BasisStatus> basis;
};

/// Solve @p lp by sifting in @p solver, whose options are used for every
/// solve and whose loaded LP, basis and edits are dropped. Its limits (time,
/// deadline, stop flag, iterations) cover the whole call. Best with
/// `retain_dse_weights`, `dse_exact_pivot_weight` and DseFallbackRule::HiGHS
/// (#606), as it was measured. The solver's options and iteration limit are
/// restored; its other state on return is that of the last LP it solved: the
/// last restricted LP, or the full LP (Outcome).
///
/// An infeasible restricted LP starts phase 1: an artificial column per row
/// and direction, cost 1 and the others 0, sifted until the artificials are
/// 0 (then they are removed and the real costs put back) or no column prices
/// out with them above 0. Infeasible is returned only when the duals then
/// bound the artificials of every point of @p lp away from 0, each column
/// left out moved over its whole range and each nonbasic variable of the
/// restricted LP over its room (an infinite range or room with a reduced
/// cost that improves at all proves nothing); otherwise the full LP is solved
/// from scratch and gives the verdict (FullSolve). Optimal is returned
/// only for a point that holds every row of @p lp to 1e-6 (pointViolation),
/// or for the full LP's own solve. Integrality is not looked at.
[[nodiscard]] SiftingResult solveSifting(const LpProblem& lp, DualSimplexSolver& solver,
                                         const SiftingOptions& options = {});

}  // namespace mipx
