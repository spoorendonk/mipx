#pragma once

#include "mipx/dual_simplex.h"
#include "mipx/lp_problem.h"

#include <functional>
#include <vector>

namespace mipx {

/// Lazy rows (#617, #630): leave out the inequality rows an approximate point
/// holds with room to spare, solve the rest with the dual simplex, add the
/// violated rows with the basis kept (it stays dual feasible) and repeat until
/// none is violated. Sifting on the dual side: the omitted rows are slack at
/// the optimum, with dual value 0 and basic logicals.
struct LazyRowsOptions {
    /// Iterations of the plain PDHG that gives the approximate point, and the
    /// relative slack at that point above which a row is left out.
    Int pdhg_iterations = 200;
    Real slack_threshold = 0.1;
    /// Leave rows out only when at least this share of them all is: below it
    /// the rows left out save too little. 0 leaves out whatever is marked.
    Real min_omitted_share = 1.0 / 3.0;
    /// Rounds before the rest of the rows are added at once, and how many of
    /// those may come from an unbounded relaxation.
    Int max_rounds = 40;
    Int max_unbounded_rounds = 10;
    /// A re-solve after rows are added that takes more iterations than the
    /// first relaxation did, and more than this, stops, and the full LP is
    /// solved from scratch: its warm starts do not pay.
    Int min_resolve_iterations = 1000;
    /// Called after every solve, with the solver: its counters cover one
    /// solve only, so a caller that wants the total reads them here.
    std::function<void(const DualSimplexSolver&)> after_solve;
};

struct LazyRowsStats {
    enum class Outcome {
        /// The rounds gave the answer, or a limit ended them.
        Rounds,
        /// Too few rows were left out (LazyRowsOptions::min_omitted_share).
        TooFewOmitted,
        /// A re-solve passed its iteration cap, a solve ended in an error, or
        /// the rounds' point misses a row by more than 1e-6, and the full LP
        /// was solved from scratch.
        FullSolve,
    };
    Outcome outcome = Outcome::Rounds;
    Int rounds = 0;
    /// Rounds whose relaxation was unbounded.
    Int unbounded_rounds = 0;
    /// Rows in the first relaxation, added later, and in the last one.
    Index initial_rows = 0;
    Index rows_added = 0;
    Index final_rows = 0;
    double detect_seconds = 0.0;
};

struct LazyRowsResult {
    /// The verdict and objective, and the iterations and work units of all the
    /// simplex solves; choosing the rows and scanning for violations is not
    /// in them.
    LpResult result;
    LazyRowsStats stats;
    /// Of the full LP, when Optimal, else empty. The basis has an entry per
    /// column and then per row; the rows left out have a basic logical and a
    /// dual value of 0.
    std::vector<Real> primals;
    std::vector<Real> duals;
    std::vector<BasisStatus> basis;
};

/// Solve @p lp with lazy rows in @p solver, whose options are used for every
/// solve and whose loaded LP, basis and edits are dropped. Its limits (time,
/// deadline, stop flag, iterations) cover the whole call. Best with `retain_dse_weights`,
/// `dse_exact_pivot_weight` and DseFallbackRule::HiGHS (#606): with the default pricing a warm
/// re-solve can cost more than a cold one. The solver's options and iteration
/// limit are restored; its other state on return is that of the last LP it
/// solved: the last relaxation, or the full LP (Outcome).
///
/// An infeasible relaxation proves @p lp infeasible. An unbounded one proves
/// nothing: rows that cut its ray are added, else the rest of the rows.
/// Optimal is returned only for a point that holds every row of @p lp to 1e-6
/// (pointViolation), or for the full LP's own solve, whose tolerances are the
/// solver's: a point the rounds miss by more costs that second solve.
/// Integrality is not looked at.
[[nodiscard]] LazyRowsResult solveLazyRows(const LpProblem& lp, DualSimplexSolver& solver,
                                           const LazyRowsOptions& options = {});

}  // namespace mipx
