// Translated from HiGHS 1.16.1: highs/presolve/HPresolveDominatedCols.cpp
// (HPresolve::dominatedColumns), with the deviations named below. HiGHS's
// licence is in presolve_clique_table.h.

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

/// The work findDominatedColumns may do beyond its limit for each column fixed.
inline constexpr std::int64_t kDominatedColumnBonus = 10'000;

/// Pairwise dominated columns of a MIP (#966). See Achterberg et al. 2020,
/// "Presolve Reductions in Mixed Integer Programming", section 6.4, and
/// Gamrath et al. 2015, "Progress in presolving for mixed integer
/// programming".
///
/// With every row written as <=, x_j dominates x_k if neither its cost nor any
/// of its coefficients is greater than x_k's (in a row with two finite sides
/// they are equal). Raising x_j and lowering x_k by the same amount then keeps
/// every row and costs nothing, so in some optimum x_j is at its upper bound
/// or x_k at its lower. Each of the two may also stand for its negation, which
/// gives the cases with the other bounds. A column is fixed in two cases:
/// - the rows imply x_j's upper bound: the shift can always go on to x_k's
///   lower bound, where x_k is fixed. Or they imply x_k's lower bound, and x_j
///   is fixed at its upper. A missing bound counts as implied.
/// - x_j at its upper bound brings x_k to its lower, so x_k is there either way
///   (Gamrath et al., Theorem 3): some row then forces x_k down, or x_k can go
///   down at no cost and no row needs it. With two covering columns, x_j at 1
///   meets every row of x_k. x_j is fixed at its upper bound by the mirror
///   image, with x_k at its lower.
///
/// Which pairs are compared:
/// - an integer and a continuous column in the first case only, and only to fix
///   the integer one: the shift that takes the continuous one to its bound need
///   not be whole.
/// - an integer column is fixed only at a whole bound.
/// - two equal columns dominate each other: only one is fixed, as a fixed
///   column takes no further part.
///
/// Deviations from HiGHS: costs and coefficients are compared exactly, where
/// HiGHS allows 1e-9, and so are the rows in the second case, which only
/// forgoes fixings. Its third way to fix, by a common clique of x_j and x_k, is
/// left out: it made 7 of the rule's 163,477 fixings on the 74 MIPLIB models it
/// reaches most. Where Theorem 3 only
/// tightens a bound, the bound is left as it is. A row that gets short by a
/// fixing is left to the rest of presolve.
///
/// `view` is the model with its removed rows free and its removed columns
/// fixed and empty; its objective is not read. `cost` is the objective as a
/// minimization. The search takes at most `work_limit` units of work, and
/// kDominatedColumnBonus more for each column fixed.
[[nodiscard]] DominatedColumns findDominatedColumns(const LpProblem& view,
                                                    std::span<const Real> cost,
                                                    std::int64_t work_limit,
                                                    const Deadline& deadline);

}  // namespace mipx
