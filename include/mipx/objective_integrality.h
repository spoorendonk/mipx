#pragma once

#include "mipx/core.h"

namespace mipx {

struct LpProblem;

/// Objective integrality (#261, after SCIP's SCIPprobCheckObjIntegral and
/// SCIPprobScaleObj, Achterberg 2007, Sec. 3.3.7). When every unfixed column
/// with a nonzero objective coefficient takes integer values and the
/// coefficients are integer multiples of one scale s, every solution's
/// objective is offset + k s for an integer k. A solution better than the
/// incumbent is then better by at least s, and a node whose LP bound comes
/// within s of the incumbent holds none.
///
/// With columns implied integer (#999) that may hold for a best solution only:
/// its value is on the lattice, while another, an incumbent among them, can be
/// off it. So a cutoff is always a lattice point below the incumbent, never the
/// incumbent less s.
struct ObjectiveLattice {
    /// The lattice spacing s, > 0 when the objective was found integral.
    Real scale = 0.0;
    /// The objective offset plus the fixed columns' contribution.
    Real offset = 0.0;
    /// Continuous columns with a cost taken as integer: those an equation makes
    /// integral in every solution, and those integral in a best one only.
    Index implied_by_equation = 0;
    Index implied_at_best = 0;

    [[nodiscard]] bool detected() const { return scale > 0.0; }

    /// The bound a node's LP objective must stay below to hold a solution
    /// better than the incumbent: incumbent - 1e-6 without a lattice, else the
    /// last lattice point at or below that, plus a margin for the LP bound's
    /// rounding (on the lattice, incumbent - s + margin). Never above
    /// incumbent - 1e-6, which it falls back to when the margin would
    /// swallow s.
    [[nodiscard]] Real pruneBound(Real incumbent) const;

    /// A lower bound on the optimum raised to the next lattice point (#1008,
    /// after HiGHS's HighsMipSolver::cleanupSolve). One within pruneBound's
    /// margin above a lattice point stays as it is, since the LP's rounding may
    /// have put it there. Without a lattice, the bound itself.
    ///
    /// For a bound on the whole model only, whose best solution is on the
    /// lattice. With columns implied integer at a best solution only, the best
    /// one of a part of it (a node, a fixed domain) can be off the lattice, and
    /// so below the result.
    [[nodiscard]] Real roundUpBound(Real bound) const;

private:
    /// What an LP bound near value may be off by through rounding.
    [[nodiscard]] Real margin(Real value) const;
};

/// The lattice of problem's objective, or a default (undetected) one. Columns
/// fixed by their bounds go into the offset whatever their type; any other
/// continuous or semi-continuous column with a nonzero coefficient means no
/// lattice. The scale is found much as SCIP finds its objective scalar: a
/// rational p/q within 1e-9 (absolute) of each coefficient with q <= 1000,
/// the lcm m of the q's at most 1e6, and s = gcd(m c_j) / m. The lattice is
/// then rejected when the coefficients' rounding, summed over each column's
/// largest bound magnitude, could move a solution off it by more than a tenth
/// of pruneBound's margin (with an infinite bound: when a coefficient is not
/// the double nearest to its p/q).
///
/// With accept_implied a continuous column y counts as integer too when its
/// rows make it one, after HiGHS: either in some equation, or in every row and
/// with y's own finite bounds whole, all other columns are integer and their
/// coefficients and the finite sides are exact multiples of y's coefficient,
/// which is at least 1 in magnitude.
[[nodiscard]] ObjectiveLattice detectObjectiveLattice(const LpProblem& problem,
                                                      bool accept_implied = false);

}  // namespace mipx
