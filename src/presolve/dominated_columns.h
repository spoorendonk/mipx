#pragma once

#include "mipx/core.h"
#include "mipx/deadline.h"

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace mipx {

struct LpProblem;

/// The columns findDominatedColumns fixes, with their values, in the order
/// found. All of them hold together.
struct DominatedColumns {
    std::vector<std::pair<Index, Real>> fixed;
    /// Candidates and nonzeros looked at.
    std::int64_t work = 0;
    /// The search stopped at its work limit or deadline. What it found stays
    /// valid.
    bool stopped = false;
};

/// Pairwise dominated columns of a MIP (#966), after HiGHS 1.16.1's
/// HPresolve::dominatedColumns (HPresolveDominatedCols.cpp; its licence is in
/// presolve_clique_table.h). See Achterberg et al. 2020, "Presolve Reductions
/// in Mixed Integer Programming", section 6.4, and Gamrath et al. 2015,
/// "Progress in presolving for mixed integer programming".
///
/// With every row written as <=, x_j dominates x_k if neither its cost nor any
/// of its coefficients is greater than x_k's (in a row with two finite sides
/// they are equal). Raising x_j and lowering x_k by the same amount then keeps
/// every row and costs nothing, so in some optimum x_j is at its upper bound
/// or x_k at its lower. If the rows imply x_j's upper bound, the shift can
/// always go on to x_k's lower bound, where x_k is fixed. Each of the two may
/// also stand for its negation, which gives the cases with the other bounds.
///
/// Which pairs are compared:
/// - an integer x_j never dominates a continuous x_k, as the shift need not be
///   whole. A continuous x_j may dominate an integer x_k.
/// - an integer x_k is fixed only at a whole bound.
/// - two equal columns dominate each other: only one is fixed, as a fixed
///   column takes no further part.
///
/// Deviations from HiGHS: costs and coefficients are compared exactly, where
/// HiGHS allows 1e-9, which only forgoes fixings. Its third way to fix, by a
/// common clique of x_j and x_k, is left out: it made 7 of the rule's 163,477
/// fixings on the 74 MIPLIB models it reaches most. So are Theorem 3's
/// tightened bounds (Gamrath et al.). A row that gets short by a fixing is
/// left to the rest of presolve.
///
/// `view` is the model with its removed rows free and its removed columns
/// fixed and empty; its objective is not read. `cost` is the objective as a
/// minimization. The search takes at most `work_limit` units of work, and
/// 10,000 more for each column fixed.
[[nodiscard]] DominatedColumns findDominatedColumns(const LpProblem& view,
                                                    std::span<const Real> cost,
                                                    std::int64_t work_limit,
                                                    const Deadline& deadline);

}  // namespace mipx
