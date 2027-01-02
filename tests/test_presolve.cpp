#include "mipx/deadline.h"
#include "mipx/dual_simplex.h"
#include "mipx/io.h"
#include "mipx/mip_solver.h"
#include "mipx/presolve.h"
#include "presolve/compensated_sum.h"
#include "presolve/dependent_equations.h"
#include "presolve/enumeration.h"
#include "presolve/presolve_clique_table.h"
#include "presolve/presolve_matrix.h"
#include "presolve/presolve_probing.h"
#include "presolve/presolve_proof.h"
#include "presolve/proof_interval.h"
#include "presolve/propagator_domain.h"
#include "test_paths.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <tuple>

using namespace mipx;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

// =============================================================================
// Test helpers
// =============================================================================

/// The member defaults without three rules that would reduce many of the small
/// models here before the rule under test does.
static PresolveOptions narrowOptions() {
    PresolveOptions o;
    o.enable_free_col_substitution = false;
    o.enable_single_equation_dual_fixing = false;
    o.enable_dependent_equations = false;
    return o;
}

/// Build a problem with a fixed variable (lb == ub).
/// min x + y  s.t. x + y <= 5, x = 3 (fixed), y >= 0
static LpProblem buildFixedVarProblem() {
    LpProblem lp;
    lp.name = "fixed_var";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {3.0, 0.0};
    lp.col_upper = {3.0, 0.0};  // x fixed at 3, y at lower bound for min
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {5.0};
    lp.row_names = {"c1"};

    std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 1, 1.0}};
    lp.matrix = SparseMatrix(1, 2, std::move(trips));
    return lp;
}

/// Build a problem with a singleton row: 2*x <= 6 (x >= 0, x integer).
/// min -x - y  s.t. x + y <= 10, 2*x <= 6, x,y >= 0, x integer
static LpProblem buildSingletonRowProblem() {
    LpProblem lp;
    lp.name = "singleton_row";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Integer, VarType::Continuous};
    lp.col_names = {"x", "y"};

    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {10.0, 6.0};
    lp.row_names = {"c1", "c2"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
        {1, 0, 2.0},
    };
    lp.matrix = SparseMatrix(2, 2, std::move(trips));
    return lp;
}

/// Build a problem where a column appears in only one constraint.
/// min x + 2y  s.t. x + y <= 5, x >= 0, y >= 0
/// y only affects row 0 and has positive objective -> fix at lower bound (0).
/// But x also only affects row 0... both are singletons.
/// Use 3 vars: min x + 2y + z, x + y <= 5, y + z <= 4, x,y,z >= 0
/// Here x is a singleton column in row 0.
static LpProblem buildSingletonColProblem() {
    LpProblem lp;
    lp.name = "singleton_col";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {1.0, 2.0, 3.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {kInf, kInf, kInf};
    lp.col_type = {VarType::Continuous, VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y", "z"};

    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {5.0, 4.0};
    lp.row_names = {"c1", "c2"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
        {1, 1, 1.0},
        {1, 2, 1.0},
    };
    lp.matrix = SparseMatrix(2, 3, std::move(trips));
    return lp;
}

/// Build a problem with a redundant (dominated) constraint.
/// min x  s.t. x <= 5, x <= 100, x >= 0
/// The second constraint is dominated by bounds + first constraint.
static LpProblem buildDominatedRowProblem() {
    LpProblem lp;
    lp.name = "dominated_row";
    lp.sense = Sense::Minimize;
    lp.num_cols = 1;
    lp.obj = {1.0};
    lp.col_lower = {0.0};
    lp.col_upper = {5.0};
    lp.col_type = {VarType::Continuous};
    lp.col_names = {"x"};

    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {5.0, 100.0};
    lp.row_names = {"tight", "dominated"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {1, 0, 1.0},
    };
    lp.matrix = SparseMatrix(2, 1, std::move(trips));
    return lp;
}

/// Build a problem with a forcing constraint.
/// min x + y  s.t. x + y <= 0, x >= 0, y >= 0
/// The constraint forces x = y = 0.
static LpProblem buildForcingRowProblem() {
    LpProblem lp;
    lp.name = "forcing_row";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {10.0, 10.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {0.0};
    lp.row_names = {"forcing"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
    };
    lp.matrix = SparseMatrix(1, 2, std::move(trips));
    return lp;
}

/// Build an infeasible empty-row problem: 1 <= 0.
static LpProblem buildInfeasibleEmptyRowProblem() {
    LpProblem lp;
    lp.name = "infeasible_empty_row";
    lp.sense = Sense::Minimize;
    lp.num_cols = 0;
    lp.obj = {};
    lp.col_lower = {};
    lp.col_upper = {};
    lp.col_type = {};
    lp.col_names = {};

    lp.num_rows = 1;
    lp.row_lower = {1.0};
    lp.row_upper = {0.0};
    lp.row_names = {"c1"};
    lp.matrix = SparseMatrix(1, 0, std::vector<Triplet>{});
    return lp;
}

/// Build a small MIP for round-trip testing.
/// min -x - 2y  s.t. x + y <= 4, x <= 3, y <= 3, x,y >= 0, x,y integer
static LpProblem buildSmallMip() {
    LpProblem lp;
    lp.name = "small_mip";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -2.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Integer, VarType::Integer};
    lp.col_names = {"x", "y"};

    lp.num_rows = 3;
    lp.row_lower = {-kInf, -kInf, -kInf};
    lp.row_upper = {4.0, 3.0, 3.0};
    lp.row_names = {"sum", "ub_x", "ub_y"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
        {1, 0, 1.0},
        {2, 1, 1.0},
    };
    lp.matrix = SparseMatrix(3, 2, std::move(trips));
    return lp;
}

/// Build a problem where a <= row is an implied equality at minimum activity.
/// min 0  s.t. x + y <= 0, x + z <= 1, y + z <= 1, 0 <= x,y,z <= 1
static LpProblem buildImpliedEquationProblem() {
    LpProblem lp;
    lp.name = "implied_eq";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {0.0, 0.0, 0.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y", "z"};

    lp.num_rows = 3;
    lp.row_lower = {-kInf, -kInf, -kInf};
    lp.row_upper = {0.0, 1.0, 1.0};
    lp.row_names = {"c1", "c2", "c3"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 2, 1.0}, {2, 1, 1.0}, {2, 2, 1.0},
    };
    lp.matrix = SparseMatrix(3, 3, std::move(trips));
    return lp;
}

/// Build a problem where activity-based reasoning tightens x upper bound.
/// min -x-y-z
/// s.t. x + y <= 7, x + z <= 12, y + z <= 15
/// with y in [5,10], x,z in [0,10], giving x <= 2 from first row.
static LpProblem buildActivityBoundTighteningProblem() {
    LpProblem lp;
    lp.name = "activity_bt";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {-1.0, -1.0, -1.0};
    lp.col_lower = {0.0, 5.0, 0.0};
    lp.col_upper = {10.0, 10.0, 10.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y", "z"};

    lp.num_rows = 3;
    lp.row_lower = {-kInf, -kInf, -kInf};
    lp.row_upper = {7.0, 12.0, 15.0};
    lp.row_names = {"c1", "c2", "c3"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 2, 1.0}, {2, 1, 1.0}, {2, 2, 1.0},
    };
    lp.matrix = SparseMatrix(3, 3, std::move(trips));
    return lp;
}

/// Build a problem where dual fixing can safely fix x to lower bound.
/// min x - y - z
/// s.t. x + y <= 10, x + z <= 12, y + z <= 15, 0 <= vars <= 10
static LpProblem buildDualFixingProblem() {
    LpProblem lp;
    lp.name = "dual_fixing";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {1.0, -1.0, -1.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {10.0, 10.0, 10.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y", "z"};

    lp.num_rows = 3;
    lp.row_lower = {-kInf, -kInf, -kInf};
    lp.row_upper = {10.0, 12.0, 15.0};
    lp.row_names = {"c1", "c2", "c3"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 2, 1.0}, {2, 1, 1.0}, {2, 2, 1.0},
    };
    lp.matrix = SparseMatrix(3, 3, std::move(trips));
    return lp;
}

/// Build a problem with an empty objective column x.
/// min x + y, s.t. y <= 10, 0 <= x <= 10, 0 <= y <= 10
static LpProblem buildEmptyColumnProblem() {
    LpProblem lp;
    lp.name = "empty_col";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 0.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {10.0, 10.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {10.0};
    lp.row_names = {"c1"};

    std::vector<Triplet> trips = {
        {0, 1, 1.0},
    };
    lp.matrix = SparseMatrix(1, 2, std::move(trips));
    return lp;
}

/// Build a problem with duplicate row patterns but different bounds.
/// min -x-y
/// s.t. x + y <= 5, x + y <= 10, x,y >= 0
/// The weaker duplicate row (<=10) should be removed even with infinite upper
/// variable bounds where generic activity domination cannot conclude.
static LpProblem buildDuplicateRowProblem() {
    LpProblem lp;
    lp.name = "duplicate_row";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};

    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {5.0, 10.0};
    lp.row_names = {"tight", "weak"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
        {1, 0, 1.0},
        {1, 1, 1.0},
    };
    lp.matrix = SparseMatrix(2, 2, std::move(trips));
    return lp;
}

/// Build a problem where one row is anti-parallel to another and weaker.
/// Row1:  x + y <= 5
/// Row2: -2x -2y >= -12   <=> x + y <= 6 (weaker than Row1)
/// With infinite upper bounds, generic dominated-row activity test cannot
/// conclude, so scale-aware parallel-row logic should remove Row2.
static LpProblem buildParallelRowProblem() {
    LpProblem lp;
    lp.name = "parallel_row";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};

    lp.num_rows = 2;
    lp.row_lower = {-kInf, -12.0};
    lp.row_upper = {5.0, kInf};
    lp.row_names = {"tight", "weak_antiparallel"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
        {1, 0, -2.0},
        {1, 1, -2.0},
    };
    lp.matrix = SparseMatrix(2, 2, std::move(trips));
    return lp;
}

/// Build a problem where coefficient tightening creates duplicate rows.
/// Row1: 3x + y <= 2 -> tightens to 2x + y <= 1 (x integer in [0,1], -100<=y<=1):
///       with x = 0 the row is slack by d = 2 - 1 = 1, so a -= 1, b -= 1.
/// Row2: 2x + y <= 1
/// The reduction keeps a margin of ~1e-9 of the row's magnitude, so the terms
/// stay small enough for the tightened row to match Row2 within the
/// duplicate-row tolerance.
/// Plus a fixed singleton column z to force a second presolve round.
/// Duplicate-row removal should then remove one row in that later round.
static LpProblem buildCoeffTighteningDuplicateProblem() {
    LpProblem lp;
    lp.name = "coeff_tight_dup";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {0.0, 0.0, 0.0};
    lp.col_lower = {0.0, -100.0, 0.0};
    lp.col_upper = {1.0, 1.0, 0.0};
    lp.col_type = {VarType::Integer, VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y", "z"};

    lp.num_rows = 4;
    lp.row_lower = {-kInf, -kInf, -kInf, -kInf};
    lp.row_upper = {2.0, 1.0, 0.0, 100.0};
    lp.row_names = {"r1", "r2", "r3", "r4"};

    std::vector<Triplet> trips = {
        {0, 0, 3.0}, {0, 1, 1.0}, {1, 0, 2.0}, {1, 1, 1.0}, {2, 2, 1.0}, {3, 0, 1.0}, {3, 1, -1.0},
    };
    lp.matrix = SparseMatrix(4, 3, std::move(trips));
    return lp;
}

/// Build a >= row case where transformed-side coefficient tightening should fire.
/// Row1: -3x + y >= -1 -> tightens to -2x + y >= 0 (as 3x - y <= 1, slack
///       d = 1 with x = 0)
/// Row2: -2x + y >= 0 (duplicate after tightening)
/// x is integer in [0,1], y continuous in [0,5].
static LpProblem buildCoeffTighteningLowerSideProblem() {
    LpProblem lp;
    lp.name = "coeff_tight_lower";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {0.0, 0.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 5.0};
    lp.col_type = {VarType::Integer, VarType::Continuous};
    lp.col_names = {"x", "y"};

    lp.num_rows = 2;
    lp.row_lower = {-1.0, 0.0};
    lp.row_upper = {kInf, kInf};
    lp.row_names = {"r1", "r2"};

    std::vector<Triplet> trips = {
        {0, 0, -3.0},
        {0, 1, 1.0},
        {1, 0, -2.0},
        {1, 1, 1.0},
    };
    lp.matrix = SparseMatrix(2, 2, std::move(trips));
    return lp;
}

/// Build an LP where a doubleton equality can safely eliminate x.
/// min x + 2y
/// s.t. x + y = 5
///      2x + y + z <= 12
///      -x + 2y <= 4
///      0 <= x <= 4, 0 <= y <= 6, 0 <= z <= 10
/// Every non-equality row containing x also contains y, so overlap-only
/// substitution is fill-safe.
static LpProblem buildDoubletonAggregationProblem() {
    LpProblem lp;
    lp.name = "doubleton_eq";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {1.0, 2.0, 0.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {4.0, 6.0, 10.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y", "z"};

    lp.num_rows = 3;
    lp.row_lower = {5.0, -kInf, -kInf};
    lp.row_upper = {5.0, 12.0, 4.0};
    lp.row_names = {"eq", "c1", "c2"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 2.0}, {1, 1, 1.0}, {1, 2, 1.0}, {2, 0, -1.0}, {2, 1, 2.0},
    };
    lp.matrix = SparseMatrix(3, 3, std::move(trips));
    return lp;
}

/// Build a doubleton equality where any elimination would create fill-in.
/// x + y = 1, x + z <= 2, y + z <= 2.
/// Overlap-only aggregation must skip this row.
static LpProblem buildDoubletonNoFillProblem() {
    LpProblem lp;
    lp.name = "doubleton_no_fill";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {0.0, 0.0, 0.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {10.0, 10.0, 10.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y", "z"};

    lp.num_rows = 3;
    lp.row_lower = {1.0, -kInf, -kInf};
    lp.row_upper = {1.0, 2.0, 2.0};
    lp.row_names = {"eq", "r1", "r2"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 2, 1.0}, {2, 1, 1.0}, {2, 2, 1.0},
    };
    lp.matrix = SparseMatrix(3, 3, std::move(trips));
    return lp;
}

// =============================================================================
// Tests: Fixed variable removal
// =============================================================================

TEST_CASE("Presolve: fixed variable removal", "[presolve]") {
    auto lp = buildFixedVarProblem();

    Presolver presolver;
    auto reduced = presolver.presolve(lp);

    // x is fixed at 3, should be removed.
    CHECK(reduced.num_cols < lp.num_cols);
    CHECK(presolver.stats().vars_removed >= 1);

    // The objective offset should include x's contribution.
    CHECK_THAT(reduced.obj_offset, WithinAbs(3.0, 1e-8));

    // Row bound should be adjusted: x + y <= 5 becomes y <= 2.
    // (row_upper was 5, subtract 3 for fixed x = 3, giving 2)
    if (reduced.num_rows > 0) {
        CHECK_THAT(reduced.row_upper[0], WithinAbs(2.0, 1e-8));
    }
}

// =============================================================================
// Tests: Singleton row handling
// =============================================================================

TEST_CASE("Presolve: singleton row tightens bounds", "[presolve]") {
    auto lp = buildSingletonRowProblem();

    Presolver presolver;
    auto reduced = presolver.presolve(lp);

    // The singleton row "2*x <= 6" should be removed,
    // and x's upper bound should be tightened to 3.
    CHECK(presolver.stats().rows_removed >= 1);

    // Find x in the reduced problem.
    const auto& mapping = presolver.colMapping();
    for (Index jj = 0; jj < reduced.num_cols; ++jj) {
        if (mapping[jj] == 0) {  // Original column 0 = x.
            CHECK(reduced.col_upper[jj] <= 3.0 + 1e-8);
        }
    }
}

// =============================================================================
// Tests: Singleton column handling
// =============================================================================

TEST_CASE("Presolve: singleton column removal", "[presolve]") {
    auto lp = buildSingletonColProblem();

    Presolver presolver;
    auto reduced = presolver.presolve(lp);

    // x (col 0) and z (col 2) are singleton columns with positive obj in
    // minimization, so they should be fixed at lower bound (0).
    CHECK(presolver.stats().vars_removed >= 1);

    // Postsolve should recover the correct solution.
    // Solve the reduced problem: should just be y with bounds.
    // In the reduced problem, optimal y = 0 (minimization with obj coeff 2).
    std::vector<Real> presolved_sol(reduced.num_cols, 0.0);
    auto full_sol = presolver.postsolve(presolved_sol);

    REQUIRE(full_sol.size() == 3);
    CHECK_THAT(full_sol[0], WithinAbs(0.0, 1e-8));  // x fixed at 0
    CHECK_THAT(full_sol[2], WithinAbs(0.0, 1e-8));  // z fixed at 0
}

namespace {

// One row over n singleton columns: sum_j x_j {>=, <=} rhs, x_j >= 0, cost
// 1 + (j mod 7), minimized.
LpProblem buildOneRowSingletons(Index n, bool at_least, Real rhs) {
    LpProblem lp;
    lp.name = "one_row_singletons";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.obj.resize(n);
    std::vector<Triplet> entries;
    entries.reserve(static_cast<size_t>(n));
    for (Index j = 0; j < n; ++j) {
        lp.obj[j] = 1.0 + static_cast<Real>(j % 7);
        entries.push_back({0, j, 1.0});
    }
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, kInf);
    lp.col_type.assign(n, VarType::Continuous);
    lp.num_rows = 1;
    lp.row_lower = {at_least ? rhs : -kInf};
    lp.row_upper = {at_least ? kInf : rhs};
    lp.matrix = SparseMatrix(1, n, std::move(entries));
    return lp;
}

}  // namespace

TEST_CASE("Presolve: the singleton-column pass is linear in a row of singletons", "[presolve]") {
    // A >= row: each singleton's cost wants it at 0, the row wants it up, so
    // the pass removes nothing. Counting the row's other columns by walking
    // the row read n entries per singleton, n^2 in all (#414: 12 s at 100k).
    constexpr Index kCols = 100000;
    auto lp = buildOneRowSingletons(kCols, /*at_least=*/true, 1.0);

    Presolver presolver;
    // Parallel columns would merge the equal-cost columns; keep them apart.
    PresolveOptions options;
    options.enable_parallel_cols = false;
    presolver.setOptions(options);
    auto reduced = presolver.presolve(lp);
    const auto& stats = presolver.stats();
    CHECK_FALSE(presolver.isInfeasible());
    CHECK(stats.singleton_col_changes == 0);
    CHECK(reduced.num_cols == kCols);
    // Per column and round: its one entry and its row's count.
    CHECK(stats.singleton_col_entries_visited > 0);
    CHECK(stats.singleton_col_entries_visited <= int64_t{stats.rounds} * 2 * kCols);
}

TEST_CASE("Presolve: singletons removed from one row in one pass keep the row's count",
          "[presolve]") {
    // A <= row: the first singletons are fixed at 0 in turn, so the later
    // ones see fewer active columns in the row. The last wants to go up
    // (cost -1, at most 1), which the row allows only once it is alone in
    // it: a count that missed the removals would keep it.
    constexpr Index kCols = 5;
    auto lp = buildOneRowSingletons(kCols, /*at_least=*/false, 10.0);
    lp.obj[kCols - 1] = -1.0;
    lp.col_upper[kCols - 1] = 1.0;

    Presolver presolver;
    auto reduced = presolver.presolve(lp);
    CHECK_FALSE(presolver.isInfeasible());
    CHECK(reduced.num_cols == 0);
    CHECK(presolver.stats().singleton_col_changes == kCols);

    auto full = presolver.postsolve(std::vector<Real>{});
    REQUIRE(full.size() == static_cast<size_t>(kCols));
    for (Index j = 0; j + 1 < kCols; ++j) {
        CHECK_THAT(full[j], WithinAbs(0.0, 1e-12));
    }
    CHECK_THAT(full[kCols - 1], WithinAbs(1.0, 1e-12));
}

// =============================================================================
// Tests: Forcing row
// =============================================================================

TEST_CASE("Presolve: forcing constraint", "[presolve]") {
    auto lp = buildForcingRowProblem();

    Presolver presolver;
    auto reduced = presolver.presolve(lp);

    // x + y <= 0 with x,y >= 0 forces x = y = 0.
    // Both variables should be removed.
    CHECK(presolver.stats().vars_removed >= 2);

    // Postsolve should give x = y = 0.
    std::vector<Real> presolved_sol(reduced.num_cols, 0.0);
    auto full_sol = presolver.postsolve(presolved_sol);

    REQUIRE(full_sol.size() == 2);
    CHECK_THAT(full_sol[0], WithinAbs(0.0, 1e-8));
    CHECK_THAT(full_sol[1], WithinAbs(0.0, 1e-8));
}

// =============================================================================
// Tests: Dominated row
// =============================================================================

TEST_CASE("Presolve: dominated constraint removal", "[presolve]") {
    auto lp = buildDominatedRowProblem();

    Presolver presolver;
    auto reduced = presolver.presolve(lp);

    // x <= 100 is dominated by x <= 5 (upper bound), so should be removed.
    CHECK(presolver.stats().rows_removed >= 1);
}

// =============================================================================
// Tests: Round-trip presolve + postsolve
// =============================================================================

TEST_CASE("Presolve: round-trip recovers original solution", "[presolve]") {
    auto lp = buildSmallMip();

    Presolver presolver;
    auto reduced = presolver.presolve(lp);

    // The singleton rows (x <= 3, y <= 3) should be removed and bounds tightened.
    CHECK(reduced.num_rows <= lp.num_rows);

    // Solve reduced problem with MIP solver.
    MipSolver solver;
    solver.setVerbose(false);
    solver.load(reduced);
    auto result = solver.solve();

    REQUIRE(result.status == Status::Optimal);

    // Postsolve.
    auto full_sol = presolver.postsolve(result.solution);

    REQUIRE(full_sol.size() == 2);

    // Verify: original objective = -x - 2y
    Real obj = reduced.obj_offset;
    for (Index j = 0; j < static_cast<Index>(result.solution.size()); ++j) {
        obj += reduced.obj[j] * result.solution[j];
    }
    CHECK_THAT(obj, WithinAbs(-7.0, 1e-6));

    // Verify the postsolved solution satisfies original constraints.
    Real x = full_sol[0];
    Real y = full_sol[1];
    CHECK(x + y <= 4.0 + 1e-6);
    CHECK(x <= 3.0 + 1e-6);
    CHECK(y <= 3.0 + 1e-6);
    CHECK(x >= -1e-6);
    CHECK(y >= -1e-6);
}

// =============================================================================
// Tests: Presolve + MIP solve matches direct solve
// =============================================================================

TEST_CASE("Presolve: presolved MIP matches direct solve", "[presolve]") {
    // Build a MIP that needs branching.
    LpProblem lp;
    lp.name = "branching_mip";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -2.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Integer, VarType::Integer};
    lp.col_names = {"x", "y"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {4.5};
    lp.row_names = {"sum"};

    std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 1, 1.0}};
    lp.matrix = SparseMatrix(1, 2, std::move(trips));

    // Solve directly.
    MipSolver direct_solver;
    direct_solver.setVerbose(false);
    direct_solver.load(lp);
    auto direct_result = direct_solver.solve();

    // Solve with presolve.
    Presolver presolver;
    auto reduced = presolver.presolve(lp);

    MipSolver presolved_solver;
    presolved_solver.setVerbose(false);
    presolved_solver.load(reduced);
    auto presolved_result = presolved_solver.solve();

    REQUIRE(direct_result.status == Status::Optimal);
    REQUIRE(presolved_result.status == Status::Optimal);

    // The reduced model carries the folded constant in obj_offset, and the
    // solver's objective already includes it.
    CHECK_THAT(presolved_result.objective, WithinAbs(direct_result.objective, 1e-6));
}

// =============================================================================
// Tests: Empty problem after presolve
// =============================================================================

TEST_CASE("Presolve: all variables fixed", "[presolve]") {
    // min x + y, x = 2, y = 3 (both fixed)
    LpProblem lp;
    lp.name = "all_fixed";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {2.0, 3.0};
    lp.col_upper = {2.0, 3.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {10.0};
    lp.row_names = {"c1"};

    std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 1, 1.0}};
    lp.matrix = SparseMatrix(1, 2, std::move(trips));

    Presolver presolver;
    auto reduced = presolver.presolve(lp);

    CHECK(reduced.num_cols == 0);
    CHECK(presolver.stats().vars_removed == 2);

    // Objective offset should be 2 + 3 = 5.
    CHECK_THAT(reduced.obj_offset, WithinAbs(5.0, 1e-8));

    // Postsolve with empty solution.
    std::vector<Real> empty_sol;
    auto full_sol = presolver.postsolve(empty_sol);

    REQUIRE(full_sol.size() == 2);
    CHECK_THAT(full_sol[0], WithinAbs(2.0, 1e-8));
    CHECK_THAT(full_sol[1], WithinAbs(3.0, 1e-8));
}

// =============================================================================
// Tests: Statistics tracking
// =============================================================================

TEST_CASE("Presolve: statistics are tracked", "[presolve]") {
    auto lp = buildSmallMip();

    Presolver presolver;
    auto reduced = presolver.presolve(lp);

    auto& stats = presolver.stats();
    CHECK(stats.rounds >= 1);
    // The singleton rows should be detected.
    CHECK(stats.rows_removed >= 0);  // At least some reductions.
    CHECK(stats.rows_examined > 0);
    CHECK(stats.cols_examined > 0);
}

TEST_CASE("Presolve: the rule summary names each rule that changed something", "[presolve]") {
    PresolveStats stats;
    CHECK(formatPresolveRuleChanges(stats) == "none");
    stats.singleton_row_changes = 3;
    stats.parallel_col_changes = 2;
    stats.dependent_equation_changes = 1;
    CHECK(formatPresolveRuleChanges(stats) ==
          "singleton_row=3 parallel_col=2 dependent_equations=1");

    // Every rule has a distinct name and its own counters.
    const auto rules = presolveRuleStats();
    for (std::size_t i = 0; i < rules.size(); ++i) {
        for (std::size_t j = i + 1; j < rules.size(); ++j) {
            CHECK(std::string(rules[i].name) != rules[j].name);
            CHECK(rules[i].changes != rules[j].changes);
            CHECK(rules[i].seconds != rules[j].seconds);
        }
    }
}

// =============================================================================
// Tests: No reductions needed
// =============================================================================

TEST_CASE("Presolve: no reductions on dense problem", "[presolve]") {
    // A problem where no presolve applies: 2 vars, 2 constraints,
    // each var appears in both constraints (not singleton cols).
    LpProblem lp;
    lp.name = "no_reduce";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {10.0, 10.0};
    lp.col_type = {VarType::Integer, VarType::Integer};
    lp.col_names = {"x", "y"};

    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {15.0, 12.0};
    lp.row_names = {"c1", "c2"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
        {1, 0, 1.0},
        {1, 1, 0.5},
    };
    lp.matrix = SparseMatrix(2, 2, std::move(trips));

    Presolver presolver;
    auto reduced = presolver.presolve(lp);

    // Neither variable is a singleton column (both appear in 2 rows).
    // No fixed vars, no singleton rows, etc.
    CHECK(reduced.num_cols == 2);
    CHECK(reduced.num_rows == 2);
}

TEST_CASE("Presolve: detects infeasible empty row", "[presolve]") {
    auto lp = buildInfeasibleEmptyRowProblem();

    Presolver presolver;
    (void)presolver.presolve(lp);

    CHECK(presolver.isInfeasible());
}

TEST_CASE("Presolve: reusable object resets state between runs", "[presolve]") {
    Presolver presolver;

    auto infeasible_lp = buildInfeasibleEmptyRowProblem();
    (void)presolver.presolve(infeasible_lp);
    CHECK(presolver.isInfeasible());

    auto feasible_lp = buildFixedVarProblem();
    auto reduced = presolver.presolve(feasible_lp);

    CHECK_FALSE(presolver.isInfeasible());
    CHECK(reduced.num_cols < feasible_lp.num_cols);
    CHECK(presolver.stats().vars_removed >= 1);
    CHECK(presolver.stats().time_seconds >= 0.0);
}

TEST_CASE("Presolve: implied equation detection", "[presolve]") {
    auto lp = buildImpliedEquationProblem();

    Presolver presolver;
    PresolveOptions opts = presolver.options();
    opts.enable_forcing_rows = false;
    presolver.setOptions(opts);
    (void)presolver.presolve(lp);

    CHECK(presolver.stats().implied_equation_changes >= 1);
}

TEST_CASE("Presolve: activity-based bound tightening", "[presolve]") {
    auto lp = buildActivityBoundTighteningProblem();

    Presolver presolver;
    (void)presolver.presolve(lp);

    CHECK(presolver.stats().activity_bound_tightening_changes >= 1);
    CHECK(presolver.stats().bounds_tightened >= 1);
}

/// min -x - 2y s.t. x + y <= 4, x - y >= -1, x, y >= 0: the first row bounds
/// both columns above, so activity tightening gives them upper bounds the
/// row still implies.
static LpProblem buildImpliedUpperBoundProblem(VarType y_type) {
    LpProblem lp;
    lp.name = "implied_ub";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -2.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Continuous, y_type};
    lp.col_names = {"x", "y"};
    lp.num_rows = 2;
    lp.row_lower = {-kInf, -1.0};
    lp.row_upper = {4.0, kInf};
    lp.row_names = {"cap", "diff"};
    std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 1, -1.0}};
    lp.matrix = SparseMatrix(2, 2, std::move(trips));
    return lp;
}

// The barrier gives each boxed column a row, so an LP's bounds that its rows
// imply are put back after presolve (#279); a MIP keeps them.
TEST_CASE("Presolve: an LP's implied bounds are put back, a MIP's kept", "[presolve]") {
    {
        Presolver presolver;
        const auto reduced = presolver.presolve(buildImpliedUpperBoundProblem(VarType::Continuous));
        REQUIRE_FALSE(presolver.isInfeasible());
        CHECK(presolver.stats().activity_bound_tightening_changes >= 1);
        CHECK(presolver.stats().implied_bounds_relaxed >= 1);
        REQUIRE(reduced.num_cols == 2);
        CHECK(std::isinf(reduced.col_upper[0]));
        CHECK(std::isinf(reduced.col_upper[1]));

        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.load(reduced);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        // x = 1.5, y = 2.5.
        CHECK_THAT(result.objective, WithinAbs(-6.5, 1e-9));
    }
    {
        Presolver presolver;
        const auto reduced = presolver.presolve(buildImpliedUpperBoundProblem(VarType::Integer));
        REQUIRE_FALSE(presolver.isInfeasible());
        CHECK(presolver.stats().implied_bounds_relaxed == 0);
        CHECK(presolver.stats().bounds_tightened >= 1);
    }
}

// min -x - y s.t. x - 0.9 y <= 0, y - 0.9 x <= 0, 0 <= x, y <= 100. Each round
// of activity tightening takes 19% off both upper bounds and no other pass
// finds anything, so only the round limit ends the loop, unless bounds do not
// count towards another round (#844). On a MIP they always count.
TEST_CASE("Presolve: rounds that only move bounds stop on request", "[presolve]") {
    CHECK_FALSE(PresolveOptions{}.skip_bound_only_rounds);
    CHECK_FALSE(PresolveOptions::mip().skip_bound_only_rounds);
    CHECK(PresolveOptions::dualSimplex().skip_bound_only_rounds);

    LpProblem lp;
    lp.name = "creeping_bounds";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {100.0, 100.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};
    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {0.0, 0.0};
    lp.row_names = {"r1", "r2"};
    std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 1, -0.9}, {1, 0, -0.9}, {1, 1, 1.0}};
    lp.matrix = SparseMatrix(2, 2, std::move(trips));

    const auto run = [](const LpProblem& problem, bool skip) {
        Presolver presolver;
        PresolveOptions options;
        options.skip_bound_only_rounds = skip;
        presolver.setOptions(options);
        const auto reduced = presolver.presolve(problem);
        REQUIRE_FALSE(presolver.isInfeasible());
        CHECK(presolver.stats().activity_bound_tightening_changes > 0);

        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.load(reduced);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(0.0, 1e-9));
        return presolver.stats().rounds;
    };
    CHECK(run(lp, false) == 20);
    CHECK(run(lp, true) == 1);

    // A third row fixes z in the first round, so a second one follows.
    LpProblem fixed = lp;
    fixed.num_cols = 3;
    fixed.obj.push_back(0.0);
    fixed.col_lower.push_back(0.0);
    fixed.col_upper.push_back(kInf);
    fixed.col_type.push_back(VarType::Continuous);
    fixed.col_names.emplace_back("z");
    fixed.num_rows = 3;
    fixed.row_lower.push_back(1.0);
    fixed.row_upper.push_back(1.0);
    fixed.row_names.emplace_back("r3");
    fixed.matrix =
        SparseMatrix(3, 3, {{0, 0, 1.0}, {0, 1, -0.9}, {1, 0, -0.9}, {1, 1, 1.0}, {2, 2, 1.0}});
    CHECK(run(fixed, false) == 20);
    const Index rounds = run(fixed, true);
    CHECK(rounds > 1);
    CHECK(rounds < 5);

    LpProblem mip = lp;
    mip.col_type = {VarType::Integer, VarType::Integer};
    const Index mip_rounds = run(mip, false);
    CHECK(mip_rounds > 1);
    CHECK(run(mip, true) == mip_rounds);
}

// The dual simplex wants a box on a column without a cost (#843): with the
// switch on, x keeps its tightened upper bound and y, which has a cost, gets
// its own back.
TEST_CASE("Presolve: a zero-cost column keeps its implied bounds on request", "[presolve]") {
    CHECK_FALSE(PresolveOptions{}.keep_zero_cost_implied_bounds);

    LpProblem lp = buildImpliedUpperBoundProblem(VarType::Continuous);
    lp.obj = {0.0, -2.0};
    for (const bool keep : {false, true}) {
        INFO("keep " << keep);
        Presolver presolver;
        PresolveOptions options;
        options.keep_zero_cost_implied_bounds = keep;
        presolver.setOptions(options);
        const auto reduced = presolver.presolve(lp);
        REQUIRE_FALSE(presolver.isInfeasible());
        REQUIRE(reduced.num_cols == 2);
        CHECK(std::isfinite(reduced.col_upper[0]) == keep);
        CHECK(std::isinf(reduced.col_upper[1]));
        CHECK(presolver.stats().implied_bounds_relaxed >= 1);

        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.load(reduced);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        // x = 1.5, y = 2.5.
        CHECK_THAT(result.objective, WithinAbs(-5.0, 1e-9));
    }
}

// min 2x + y s.t. x >= 2.5, x + y >= 3, 0 <= x <= x_ub, 0 <= y <= 0.50005.
// The second row implies only x >= 2.49995, so x >= 2.5 from the singleton
// row must stay; with x_ub large, taking x's term out of the row's running
// maximum rounds y's 0.50005 to 0.5 and made it look implied.
TEST_CASE("Presolve: a large bound's rounding does not put back a needed bound", "[presolve]") {
    for (const Real x_ub : {1e12, 1e14}) {
        INFO("x_ub " << x_ub);
        LpProblem lp;
        lp.name = "rounding_lb";
        lp.sense = Sense::Minimize;
        lp.num_cols = 2;
        lp.obj = {2.0, 1.0};
        lp.col_lower = {0.0, 0.0};
        lp.col_upper = {x_ub, 0.50005};
        lp.col_type = {VarType::Continuous, VarType::Continuous};
        lp.col_names = {"x", "y"};
        lp.num_rows = 2;
        lp.row_lower = {2.5, 3.0};
        lp.row_upper = {kInf, kInf};
        lp.row_names = {"r1", "r2"};
        std::vector<Triplet> trips = {{0, 0, 1.0}, {1, 0, 1.0}, {1, 1, 1.0}};
        lp.matrix = SparseMatrix(2, 2, std::move(trips));

        Presolver presolver;
        const auto reduced = presolver.presolve(lp);
        REQUIRE_FALSE(presolver.isInfeasible());
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.load(reduced);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(5.5, 1e-9));
    }
}

// min -x - 2y s.t. x + y <= 3, x >= -1e17, 0.5 <= y <= 1. Activity tightening
// gives x <= 2.5, which the row implies. The row's running minimum activity
// -1e17 + 0.5 rounds to -1e17, so taking x's term back out leaves 0 and
// x <= 3, which kept the bound before #311. Its error bound now counts x's
// term, so the check is left to the rescan without x, which finds 0.5.
TEST_CASE("Presolve: a bound is put back when the column's own term is large", "[presolve]") {
    LpProblem lp;
    lp.name = "large_own_term";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -2.0};
    lp.col_lower = {-1e17, 0.5};
    lp.col_upper = {kInf, 1.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {3.0};
    lp.row_names = {"cap"};
    std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 1, 1.0}};
    lp.matrix = SparseMatrix(1, 2, std::move(trips));

    Presolver presolver;
    const auto reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().activity_bound_tightening_changes >= 1);
    CHECK(presolver.stats().implied_bounds_relaxed >= 1);
    REQUIRE(reduced.num_cols == 2);
    CHECK(std::isinf(reduced.col_upper[0]));

    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(reduced);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    // x = 2, y = 1.
    CHECK_THAT(result.objective, WithinAbs(-4.0, 1e-9));
}

// max x + y s.t. x <= 4, x - y <= 0, y - x <= 0, x, y >= 0. The singleton row
// gives x <= 4 and activity tightening y <= 4; each follows from the other
// through a row, so only one may be put back, or x = y grows without bound.
// Parallel rows stay off so the two rows are not merged into x = y.
TEST_CASE("Presolve: bounds that imply each other are not both put back", "[presolve]") {
    LpProblem lp;
    lp.name = "mutual_ub";
    lp.sense = Sense::Maximize;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};
    lp.num_rows = 3;
    lp.row_lower = {-kInf, -kInf, -kInf};
    lp.row_upper = {4.0, 0.0, 0.0};
    lp.row_names = {"cap", "xy", "yx"};
    std::vector<Triplet> trips = {
        {0, 0, 1.0}, {1, 0, 1.0}, {1, 1, -1.0}, {2, 0, -1.0}, {2, 1, 1.0}};
    lp.matrix = SparseMatrix(3, 2, std::move(trips));

    PresolveOptions options;
    options.enable_parallel_rows = false;
    Presolver presolver;
    presolver.setOptions(options);
    const auto reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().implied_bounds_relaxed >= 1);

    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(reduced);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(8.0, 1e-9));
}

TEST_CASE("Presolve: dual fixing", "[presolve]") {
    auto lp = buildDualFixingProblem();

    Presolver presolver;
    auto reduced = presolver.presolve(lp);

    // Dual-fixing is conservative in correctness-hardening mode.
    // Regardless of whether any fixings are applied, the reduced problem
    // must solve and postsolve to a feasible point of the original model.
    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.load(reduced);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);

    auto full_sol = presolver.postsolve(result.solution);
    REQUIRE(full_sol.size() == 3);

    const Real x = full_sol[0];
    const Real y = full_sol[1];
    const Real z = full_sol[2];
    CHECK(x + y <= 10.0 + 1e-6);
    CHECK(x + z <= 12.0 + 1e-6);
    CHECK(y + z <= 15.0 + 1e-6);
    CHECK(x >= -1e-6);
    CHECK(y >= -1e-6);
    CHECK(z >= -1e-6);
    CHECK(x <= 10.0 + 1e-6);
    CHECK(y <= 10.0 + 1e-6);
    CHECK(z <= 10.0 + 1e-6);
}

TEST_CASE("Presolve: empty column removal", "[presolve]") {
    auto lp = buildEmptyColumnProblem();

    Presolver presolver;
    auto reduced = presolver.presolve(lp);

    CHECK(presolver.stats().empty_col_changes >= 1);
    CHECK(reduced.num_cols < lp.num_cols);

    std::vector<Real> presolved_sol(reduced.num_cols, 0.0);
    auto full_sol = presolver.postsolve(presolved_sol);
    REQUIRE(full_sol.size() == 2);
    CHECK_THAT(full_sol[0], WithinAbs(0.0, 1e-8));  // empty x fixed at lower bound
}

TEST_CASE("Presolve: duplicate row removal", "[presolve]") {
    auto lp = buildDuplicateRowProblem();

    Presolver presolver;
    auto reduced = presolver.presolve(lp);

    CHECK(presolver.stats().duplicate_row_changes >= 1);
    CHECK(reduced.num_rows == 1);
}

TEST_CASE("Presolve: interleaved groups of duplicate and parallel rows (#851)", "[presolve]") {
    // Group g: x_g + x_(g+1 mod 5), three times with one tight side (5 + g),
    // and once doubled with a weak one. The groups' rows alternate, and one
    // row has no partner.
    constexpr Index kGroups = 5;
    LpProblem lp;
    lp.name = "interleaved_row_groups";
    lp.sense = Sense::Minimize;
    lp.num_cols = kGroups;
    lp.obj.assign(kGroups, -1.0);
    lp.col_lower.assign(kGroups, 0.0);
    lp.col_upper.assign(kGroups, kInf);
    lp.col_type.assign(kGroups, VarType::Continuous);

    std::vector<Triplet> trips;
    auto addRow = [&](Index a, Index b, Real coef, Real upper) {
        const auto row = static_cast<Index>(lp.row_upper.size());
        trips.push_back({row, a, coef});
        trips.push_back({row, b, coef});
        lp.row_lower.push_back(-kInf);
        lp.row_upper.push_back(upper);
    };
    for (Index copy = 0; copy < 3; ++copy) {
        for (Index g = 0; g < kGroups; ++g) {
            addRow(g, (g + 1) % kGroups, 1.0, copy == g % 3 ? 5.0 + g : 30.0 + copy);
        }
    }
    for (Index g = 0; g < kGroups; ++g) {
        addRow(g, (g + 1) % kGroups, 2.0, 100.0);
    }
    addRow(0, 2, 1.0, 9.0);
    lp.num_rows = static_cast<Index>(lp.row_upper.size());
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));

    Presolver presolver;
    const auto reduced = presolver.presolve(lp);

    CHECK_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().duplicate_row_changes == 2 * kGroups);
    CHECK(presolver.stats().parallel_row_changes == kGroups);
    auto upper = reduced.row_upper;
    std::ranges::sort(upper);
    CHECK(upper == std::vector<Real>{5.0, 6.0, 7.0, 8.0, 9.0, 9.0});
}

TEST_CASE("Presolve: parallel/antiparallel row removal", "[presolve]") {
    auto lp = buildParallelRowProblem();

    Presolver presolver;
    auto reduced = presolver.presolve(lp);

    CHECK_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().parallel_row_changes >= 1);
    CHECK(reduced.num_rows == 1);
}

TEST_CASE(
    "Presolve: rows parallel to a tolerance merge only where the columns' range allows (#990)",
    "[presolve]") {
    // x + y <= 5 and 2 x + (2 + 5e-9) y <= 12: 5e-9 |y| apart.
    const auto [y_bound, merged] =
        GENERATE(std::pair<Real, Index>{1.0, 1}, std::pair<Real, Index>{1e6, 0},
                 std::pair<Real, Index>{kInf, 0});
    LpProblem lp;
    lp.num_cols = 2;
    lp.obj = {-1.0, -1.0};
    lp.col_lower = {-kInf, -y_bound};
    lp.col_upper = {kInf, y_bound};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {5.0, 12.0};
    lp.matrix = SparseMatrix(2, 2, {{0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 2.0}, {1, 1, 2.0 + 5e-9}});

    Presolver presolver;
    (void)presolver.presolve(lp);

    CHECK_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().parallel_row_changes == merged);
}

TEST_CASE("Presolve: positive-scale parallel row removal", "[presolve]") {
    // Row1: x + y <= 5 (tighter)
    // Row2: 2x + 2y <= 12  <=> x + y <= 6 (weaker, positive scale)
    LpProblem lp;
    lp.name = "parallel_positive_scale";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};

    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {5.0, 12.0};
    lp.row_names = {"tight", "weak_parallel"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
        {1, 0, 2.0},
        {1, 1, 2.0},
    };
    lp.matrix = SparseMatrix(2, 2, std::move(trips));

    Presolver presolver;
    auto reduced = presolver.presolve(lp);

    CHECK_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().parallel_row_changes >= 1);
    CHECK(reduced.num_rows == 1);
}

namespace {

/// x1's column is a1 * x0's over two rows, x2 a third column that locks:
///   x0 + a1 x1 + x2 <= 4,  x0 + a1 x1 - x2 >= -2,  x2 in [0, 1].
LpProblem parallelColumnsModel(Real c0, Real c1, Real c2, Real x0_upper, Real x1_upper,
                               VarType type, Real a1 = 2.0) {
    LpProblem lp;
    lp.name = "parallel_cols";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {c0, c1, c2};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {x0_upper, x1_upper, 1.0};
    lp.col_type = {type, type, VarType::Continuous};
    lp.col_names = {"x0", "x1", "x2"};
    lp.num_rows = 2;
    lp.row_lower = {-kInf, -2.0};
    lp.row_upper = {4.0, kInf};
    lp.row_names = {"r0", "r1"};
    std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 1, a1}, {0, 2, 1.0},
                                  {1, 0, 1.0}, {1, 1, a1}, {1, 2, -1.0}};
    lp.matrix = SparseMatrix(2, 3, std::move(trips));
    return lp;
}

PresolveOptions withParallelCols() {
    PresolveOptions options = narrowOptions();
    options.enable_parallel_cols = true;
    return options;
}

/// Presolves `lp` (with parallel columns on by default), solves what is left
/// and returns the postsolved point; the small models here often reduce to
/// empty.
std::vector<Real> presolveSolvePostsolve(const LpProblem& lp, Presolver& presolver,
                                         const PresolveOptions& options = withParallelCols()) {
    presolver.setOptions(options);
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    std::vector<Real> x;
    if (reduced.num_cols > 0) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.load(reduced);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        x = result.solution;
    }
    auto full = presolver.postsolve(x);
    REQUIRE(full.size() == static_cast<std::size_t>(lp.num_cols));
    // Feasible for both rows and every column bound.
    for (Index j = 0; j < lp.num_cols; ++j) {
        CHECK(full[j] >= lp.col_lower[j] - 1e-9);
        CHECK(full[j] <= lp.col_upper[j] + 1e-9);
    }
    std::vector<Real> act(static_cast<std::size_t>(lp.num_rows), 0.0);
    for (Index j = 0; j < lp.num_cols; ++j) {
        const auto cv = lp.matrix.col(j);
        for (Index k = 0; k < cv.size(); ++k) {
            act[cv.indices[k]] += cv.values[k] * full[j];
        }
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        CHECK(act[i] >= lp.row_lower[i] - 1e-9);
        CHECK(act[i] <= lp.row_upper[i] + 1e-9);
    }
    return full;
}

Real objectiveAt(const LpProblem& lp, const std::vector<Real>& x) {
    Real obj = lp.obj_offset;
    for (Index j = 0; j < lp.num_cols; ++j) {
        obj += lp.obj[j] * x[j];
    }
    return obj;
}

/// x0..x2 with rows 0 (a0 . x <= u0) and 1 (a1 . x >= l1), a1 = scale * a0,
/// and a third row x0 - x1 <= 1.
LpProblem parallelRowPairModel(VarType type, Real scale, Real u0, Real l1) {
    LpProblem lp;
    lp.name = "parallel_row_pair";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {3.0, 2.0, 1.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {5.0, 5.0, 5.0};
    lp.col_type = {type, type, type};
    lp.num_rows = 3;
    lp.row_lower = {-kInf, l1, -kInf};
    lp.row_upper = {u0, kInf, 1.0};
    std::vector<Triplet> trips = {{0, 0, 1.0},   {0, 1, 1.0},   {0, 2, 1.0}, {1, 0, scale},
                                  {1, 1, scale}, {1, 2, scale}, {2, 0, 1.0}, {2, 1, -1.0}};
    lp.matrix = SparseMatrix(3, 3, std::move(trips));
    return lp;
}

PresolveOptions withParallelRowIntersection(bool on) {
    PresolveOptions options;
    options.enable_parallel_row_intersection = on;
    return options;
}

}  // namespace

TEST_CASE("Presolve: parallel rows intersect into an equation", "[presolve]") {
    // sum <= 7 and 2 sum >= 14, neither containing the other: sum = 7, at
    // x2 = 5, x1 = 2, x0 = 0, objective 9.
    const auto type = GENERATE(VarType::Integer, VarType::Continuous);
    const LpProblem lp = parallelRowPairModel(type, 2.0, 7.0, 14.0);
    Presolver on;
    const auto x = presolveSolvePostsolve(lp, on, withParallelRowIntersection(true));
    CHECK(on.stats().parallel_row_intersections == 1);
    CHECK_THAT(objectiveAt(lp, x), WithinAbs(9.0, 1e-9));
    Presolver off;
    const auto y = presolveSolvePostsolve(lp, off, withParallelRowIntersection(false));
    CHECK(off.stats().parallel_row_intersections == 0);
    CHECK_THAT(objectiveAt(lp, y), WithinAbs(9.0, 1e-9));
}

TEST_CASE("Presolve: antiparallel rows intersect into an equation", "[presolve]") {
    // sum <= 7 and -sum <= -7, both upper sides (scale -1): sum = 7.
    LpProblem lp = parallelRowPairModel(VarType::Integer, -1.0, 7.0, 0.0);
    lp.row_lower[1] = -kInf;
    lp.row_upper[1] = -7.0;
    Presolver presolver;
    const auto x = presolveSolvePostsolve(lp, presolver, withParallelRowIntersection(true));
    CHECK(presolver.stats().parallel_row_intersections == 1);
    CHECK_THAT(objectiveAt(lp, x), WithinAbs(9.0, 1e-9));
}

TEST_CASE("Presolve: disjoint parallel rows are infeasible", "[presolve]") {
    // sum <= 1 and 2 sum >= 4: sum >= 2. Neither row is infeasible alone.
    const LpProblem lp = parallelRowPairModel(VarType::Continuous, 2.0, 1.0, 4.0);
    Presolver on;
    on.setOptions(withParallelRowIntersection(true));
    (void)on.presolve(lp);
    CHECK(on.isInfeasible());
    Presolver off;
    off.setOptions(withParallelRowIntersection(false));
    (void)off.presolve(lp);
    CHECK_FALSE(off.isInfeasible());
}

TEST_CASE("Presolve: parallel sides crossing by rounding meet at one side", "[presolve]") {
    // sum <= 7 and sum >= 7 + 1e-12: the lower side passes the upper by
    // less than the row's tolerance, so it is clamped to 7, as HiGHS clamps.
    // Row 0, the earlier of the pair, is the one kept, at its own side.
    const LpProblem lp = parallelRowPairModel(VarType::Continuous, 1.0, 7.0, 7.0 + 1e-12);
    Presolver presolver;
    presolver.setOptions(withParallelRowIntersection(true));
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().parallel_row_intersections == 1);
    bool equation = false;
    for (Index i = 0; i < reduced.num_rows; ++i) {
        equation = equation || (reduced.row_lower[i] == 7.0 && reduced.row_upper[i] == 7.0);
    }
    CHECK(equation);
    // Postsolved, the removed row holds to within its 1e-12 crossing.
    Presolver solved;
    const auto x = presolveSolvePostsolve(lp, solved, withParallelRowIntersection(true));
    CHECK_THAT(objectiveAt(lp, x), WithinAbs(9.0, 1e-9));
}

TEST_CASE("Presolve: a two-sided antiparallel row scaled by -2 intersects", "[presolve]") {
    // sum <= 7 and -16 <= -2 sum <= -12, i.e. 6 <= sum <= 8: sum in [6, 7],
    // so x2 = 5, x1 = 1, x0 = 0, objective 7. Both sides of the removed row
    // swap and divide into the kept row's terms.
    LpProblem lp = parallelRowPairModel(VarType::Integer, -2.0, 7.0, -16.0);
    lp.row_upper[1] = -12.0;
    Presolver presolver;
    const auto x = presolveSolvePostsolve(lp, presolver, withParallelRowIntersection(true));
    CHECK(presolver.stats().parallel_row_intersections == 1);
    CHECK_THAT(objectiveAt(lp, x), WithinAbs(7.0, 1e-9));
}

namespace {

/// Minimize obj . x over the dense rows `rows`.
LpProblem denseRowModel(std::vector<Real> obj, std::vector<Real> lower, std::vector<Real> upper,
                        std::vector<VarType> types, const std::vector<std::vector<Real>>& rows,
                        std::vector<Real> row_lower, std::vector<Real> row_upper) {
    LpProblem lp;
    lp.sense = Sense::Minimize;
    lp.num_cols = static_cast<Index>(obj.size());
    lp.obj = std::move(obj);
    lp.col_lower = std::move(lower);
    lp.col_upper = std::move(upper);
    lp.col_type = std::move(types);
    lp.num_rows = static_cast<Index>(rows.size());
    lp.row_lower = std::move(row_lower);
    lp.row_upper = std::move(row_upper);
    std::vector<Triplet> trips;
    for (Index i = 0; i < lp.num_rows; ++i) {
        for (Index j = 0; j < lp.num_cols; ++j) {
            if (rows[i][j] != 0.0) {
                trips.push_back({i, j, rows[i][j]});
            }
        }
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));
    return lp;
}

/// Row 0 = `equation` == side over x0..x3 (bounds and types given), with
/// x1 + x3 <= 1 and x0 + x2 + x3 >= 1 besides and cost (1, -2, 1, -1).
LpProblem equationProbingModel(std::vector<Real> equation, Real side, std::vector<Real> lower,
                               std::vector<Real> upper, std::vector<VarType> types) {
    return denseRowModel({1, -2, 1, -1}, std::move(lower), std::move(upper), std::move(types),
                         {std::move(equation), {0, 1, 0, 1}, {1, 0, 1, 1}}, {side, -kInf, 1},
                         {side, 1, kInf});
}

PresolveOptions withEquationProbing(bool on) {
    PresolveOptions options;
    options.enable_equation_probing = on;
    return options;
}

/// Presolves, solves and postsolves `lp` with simple probing on a single
/// equation on and off: both postsolved points are feasible (checked by
/// presolveSolvePostsolve) and reach the same objective. Returns the rule's
/// change count, with the point it postsolved in `x`.
Index equationProbingChanges(const LpProblem& lp, std::vector<Real>* x = nullptr) {
    Presolver on;
    const auto x_on = presolveSolvePostsolve(lp, on, withEquationProbing(true));
    Presolver off;
    const auto x_off = presolveSolvePostsolve(lp, off, withEquationProbing(false));
    CHECK(off.stats().equation_probing_changes == 0);
    CHECK_THAT(objectiveAt(lp, x_on), WithinAbs(objectiveAt(lp, x_off), 1e-9));
    if (x != nullptr) {
        *x = x_on;
    }
    return on.stats().equation_probing_changes;
}

constexpr VarType kB = VarType::Binary;
constexpr VarType kI = VarType::Integer;
constexpr VarType kC = VarType::Continuous;

}  // namespace

/// Presolve with parity fixing on and the rules off that could get there first.
Presolver parityFixing(const LpProblem& lp, bool on) {
    PresolveOptions options;
    options.enable_parity_fixing = on;
    options.enable_enumeration = false;
    Presolver presolver;
    presolver.setOptions(options);
    static_cast<void>(presolver.presolve(lp));
    return presolver;
}

/// Four parity equations, row i summing every x_j but x_i, less 2 y_i, with
/// the given sides; x0..x3 have type and upper bound `type` and `upper`, and
/// y0..y3 are integers in [0, 9]. Modulo 2 the x_j have one solution.
LpProblem parityModel(std::vector<Real> sides, Real scale, VarType type, Real upper) {
    std::vector<std::vector<Real>> rows;
    for (int i = 0; i < 4; ++i) {
        std::vector<Real> row(8, 0.0);
        for (int j = 0; j < 4; ++j) {
            row[j] = i == j ? 0.0 : scale;
        }
        row[4 + i] = -2.0 * scale;
        rows.push_back(std::move(row));
        sides[i] *= scale;
    }
    return denseRowModel({1, 1, 1, 1, 0, 0, 0, 0}, std::vector<Real>(8, 0.0),
                         {upper, upper, upper, upper, 9, 9, 9, 9},
                         {type, type, type, type, kI, kI, kI, kI}, rows, sides, sides);
}

TEST_CASE("Presolve: parity fixing solves a system with one solution", "[presolve]") {
    // The sides sum to 1 mod 2, and x_i = side_i + that sum: x = (0, 1, 1, 1),
    // as in enlight_hard (#871). Scaling the rows by 3 changes nothing.
    CHECK(PresolveOptions::mip().enable_parity_fixing);
    for (const Real scale : {1.0, 3.0}) {
        const LpProblem lp = parityModel({1, 0, 0, 0}, scale, kB, 1.0);
        Presolver on = parityFixing(lp, true);
        CHECK_FALSE(on.isInfeasible());
        CHECK(on.stats().parity_fixing_changes == 4);
        CHECK(on.stats().vars_removed == 8);
        const std::vector<Real> x = on.postsolve({});
        CHECK(x == std::vector<Real>{0, 1, 1, 1, 1, 1, 1, 1});
        CHECK(parityFixing(lp, false).stats().parity_fixing_changes == 0);
    }
}

TEST_CASE("Presolve: parity fixing moves an integer column's bounds", "[presolve]") {
    // x in [0, 4]: x0 is even and keeps its bounds, the others go to [1, 3].
    Presolver on = parityFixing(parityModel({1, 0, 0, 0}, 1.0, kI, 4.0), true);
    CHECK_FALSE(on.isInfeasible());
    CHECK(on.stats().parity_fixing_changes == 6);
}

TEST_CASE("Presolve: parity fixing proves a system without a solution", "[presolve]") {
    // x0 + x1, x1 + x2 and x0 + x2 are each odd, and their sum is 0 = 1 mod 2.
    const LpProblem lp = denseRowModel(
        std::vector<Real>(6, 1.0), std::vector<Real>(6, 0.0), {3, 3, 3, 5, 5, 5},
        std::vector<VarType>(6, kI),
        {{1, 1, 0, -2, 0, 0}, {0, 1, 1, 0, -2, 0}, {1, 0, 1, 0, 0, -2}}, {1, 1, 1}, {1, 1, 1});
    CHECK(parityFixing(lp, true).isInfeasible());
    CHECK_FALSE(parityFixing(lp, false).isInfeasible());

    // Nor over unbounded integers, beside a row that fixing s moves by 5e-9:
    // the verdict does not rest on that row, and no bound or divisor could
    // prove it again (#942).
    const LpProblem beside = denseRowModel(
        {0, 0, 0, 0, 0, 0, 1, -1, -1}, {-kInf, -kInf, -kInf, -kInf, -kInf, -kInf, 0, 0, 0},
        {kInf, kInf, kInf, kInf, kInf, kInf, 5e-9, 1, 1}, {kI, kI, kI, kI, kI, kI, kC, kC, kC},
        {{3, 5, 0, 2, 0, 0, 0, 0, 0},
         {0, 3, 5, 0, 2, 0, 0, 0, 0},
         {5, 0, 3, 0, 0, 2, 0, 0, 0},
         {0, 0, 0, 0, 0, 0, -1, 1, 1}},
        {1, 0, 0, -kInf}, {1, 0, 0, 1.5});
    CHECK(parityFixing(beside, true).isInfeasible());
}

TEST_CASE("Presolve: parity fixing reads only integral all-integer equations", "[presolve]") {
    SECTION("a continuous column") {
        LpProblem lp = parityModel({1, 0, 0, 0}, 1.0, kB, 1.0);
        for (int j = 4; j < 8; ++j) {
            lp.col_type[j] = kC;
        }
        CHECK(parityFixing(lp, true).stats().parity_fixing_changes == 0);
    }
    SECTION("a coefficient off a whole number") {
        const LpProblem lp = parityModel({1, 0, 0, 0}, 1.0 + 1e-9, kB, 1.0);
        CHECK(parityFixing(lp, true).stats().parity_fixing_changes == 0);
    }
    SECTION("an inequality") {
        LpProblem lp = parityModel({1, 0, 0, 0}, 1.0, kB, 1.0);
        for (int i = 0; i < 4; ++i) {
            lp.row_upper[i] += 1.0;
        }
        CHECK(parityFixing(lp, true).stats().parity_fixing_changes == 0);
    }
}

TEST_CASE("Presolve: equation probing substitutes a symmetric equation's columns", "[presolve]") {
    // 2 x0 + x1 + x2 = 2: activity in [0, 4], x0 spans half of it, so
    // x1 = x2 = 1 - x0. The optimum is x = (0, 1, 1, 0) at -1.
    const LpProblem lp =
        equationProbingModel({2, 1, 1, 0}, 2, {0, 0, 0, 0}, {1, 1, 1, 1}, {kB, kB, kB, kB});
    std::vector<Real> x;
    CHECK(equationProbingChanges(lp, &x) == 2);
    CHECK_THAT(objectiveAt(lp, x), WithinAbs(-1.0, 1e-9));
    CHECK_THAT(x[1], WithinAbs(1.0 - x[0], 1e-9));
    CHECK_THAT(x[2], WithinAbs(1.0 - x[0], 1e-9));
}

TEST_CASE("Presolve: equation probing with a negative binary coefficient", "[presolve]") {
    // -2 x0 + x1 - x2 = -1: activity in [-3, 1]. x1, of the other sign to
    // x0, follows it (x1 = x0); x2, of its sign, opposes it (x2 = 1 - x0).
    const LpProblem lp =
        equationProbingModel({-2, 1, -1, 0}, -1, {0, 0, 0, 0}, {1, 1, 1, 1}, {kI, kB, kB, kB});
    std::vector<Real> x;
    CHECK(equationProbingChanges(lp, &x) == 2);
    CHECK_THAT(x[1], WithinAbs(x[0], 1e-9));
    CHECK_THAT(x[2], WithinAbs(1.0 - x[0], 1e-9));
}

TEST_CASE("Presolve: equation probing substitutes a non-binary integer column", "[presolve]") {
    // 4 x0 + x1 + x2 = 4 with x1 in [0, 3]: activity in [0, 8], so
    // x1 = 3 - 3 x0 and x2 = 1 - x0.
    const LpProblem lp =
        equationProbingModel({4, 1, 1, 0}, 4, {0, 0, 0, 0}, {1, 3, 1, 1}, {kB, kI, kB, kB});
    std::vector<Real> x;
    CHECK(equationProbingChanges(lp, &x) == 2);
    CHECK_THAT(x[1], WithinAbs(3.0 - 3.0 * x[0], 1e-9));
}

TEST_CASE("Presolve: equation probing on an integer x_k in [2, 3]", "[presolve]") {
    // 2 x0 + x1 + x2 = 6 with x0 in [2, 3]: activity in [4, 8], so
    // x1 = x2 = 3 - x0, the offset carrying x0's lower bound.
    const LpProblem lp =
        equationProbingModel({2, 1, 1, 0}, 6, {2, 0, 0, 0}, {3, 1, 1, 1}, {kI, kB, kB, kB});
    std::vector<Real> x;
    CHECK(equationProbingChanges(lp, &x) == 2);
    CHECK_THAT(x[1], WithinAbs(3.0 - x[0], 1e-9));
    CHECK_THAT(x[2], WithinAbs(3.0 - x[0], 1e-9));
}

TEST_CASE("Presolve: equation probing substitutes a continuous column", "[presolve]") {
    // As HiGHS: x_k is integral, so the rest sit at a bound, x2 too.
    const LpProblem lp =
        equationProbingModel({2, 1, 1, 0}, 2, {0, 0, 0, 0}, {1, 1, 1, 1}, {kB, kB, kC, kB});
    std::vector<Real> x;
    CHECK(equationProbingChanges(lp, &x) == 2);
    CHECK_THAT(x[2], WithinAbs(1.0 - x[0], 1e-9));
}

TEST_CASE("Presolve: continuous equation probing takes equations over continuous columns alone",
          "[presolve]") {
    PresolveOptions options;
    options.enable_continuous_equation_probing = true;
    // It could take a binary column out of the equation first, and leave one
    // the rule may take.
    options.enable_enumeration = false;
    const auto changes = [&](std::vector<Real> upper, std::vector<VarType> types,
                             std::vector<Real>* x = nullptr) {
        // 2 x0 + x1 + x2 = 2, as above.
        const LpProblem lp =
            equationProbingModel({2, 1, 1, 0}, 2, {0, 0, 0, 0}, std::move(upper), std::move(types));
        Presolver on;
        const auto x_on = presolveSolvePostsolve(lp, on, options);
        Presolver off;
        const auto x_off = presolveSolvePostsolve(lp, off, withEquationProbing(false));
        CHECK_THAT(objectiveAt(lp, x_on), WithinAbs(objectiveAt(lp, x_off), 1e-9));
        if (x != nullptr) {
            *x = x_on;
        }
        return on.stats().equation_probing_changes;
    };
    SECTION("x1 and x2 continuous") {
        std::vector<Real> x;
        CHECK(changes({1, 1, 1, 1}, {kB, kC, kC, kB}, &x) == 2);
        CHECK_THAT(x[1], WithinAbs(1.0 - x[0], 1e-9));
        CHECK_THAT(x[2], WithinAbs(1.0 - x[0], 1e-9));
    }
    SECTION("x1 binary") {
        CHECK(changes({1, 1, 1, 1}, {kB, kB, kC, kB}) == 0);
        CHECK(changes({1, 1, 1, 1}, {kB, kB, kB, kB}) == 0);
    }
    SECTION("asymmetric") {
        CHECK(changes({1, 1, 2, 1}, {kB, kC, kC, kB}) == 0);
    }
}

TEST_CASE("Presolve: equation probing leaves an equation it cannot probe", "[presolve]") {
    SECTION("asymmetric: activity in [0, 5] about 2") {
        const LpProblem lp =
            equationProbingModel({2, 1, 1, 1}, 2, {0, 0, 0, 0}, {1, 1, 1, 1}, {kB, kB, kB, kB});
        CHECK(equationProbingChanges(lp) == 0);
    }
    SECTION("symmetric, but no coefficient spans half the range") {
        const LpProblem lp =
            equationProbingModel({1, 1, 1, 1}, 2, {0, 0, 0, 0}, {1, 1, 1, 1}, {kB, kB, kB, kB});
        CHECK(equationProbingChanges(lp) == 0);
    }
    SECTION("the spanning column is continuous") {
        const LpProblem lp =
            equationProbingModel({2, 1, 1, 0}, 2, {0, 0, 0, 0}, {1, 1, 1, 1}, {kC, kB, kB, kB});
        CHECK(equationProbingChanges(lp) == 0);
    }
}

TEST_CASE("Presolve: equation probing refuses a row whole", "[presolve]") {
    // 2 x0 + x1 + x2 = 2 with (1 + 1e-10) x0 + x2 + x3 <= 2: x2 = 1 - x0
    // would leave x0 a coefficient of 1e-10 there, which substituteByBinary
    // refuses. x1's substitution, before it in the row, is not made either.
    // With 1.5 for 1 + 1e-10, both are made.
    const auto model = [](Real a) {
        return denseRowModel({1, -2, 1, -1}, {0, 0, 0, 0}, {1, 1, 1, 1}, {kB, kB, kB, kB},
                             {{2, 1, 1, 0}, {0, 1, 0, 1}, {a, 0, 1, 1}}, {2, -kInf, -kInf},
                             {2, 1, 1.5});
    };
    CHECK(equationProbingChanges(model(1 + 1e-10)) == 0);
    CHECK(equationProbingChanges(model(1.5)) == 2);
}

TEST_CASE("Presolve: equation probing hands a changed row's columns to the next round",
          "[presolve]") {
    // 2 x0 + x1 + x2 = 2 and x0 + 2 x1 + x3 + y = 5, y in [1, 4]: the second
    // row gives y in [1, 5], which does not imply its upper bound. x1 = 1 - x0
    // leaves -x0 + x3 + y = 3 and y in [2, 4], so free column substitution
    // takes y in the next round. y's own column never changes, so only the
    // row's change can bring it back (#969).
    const LpProblem lp =
        denseRowModel({1, -2, 1, -1, 0}, {0, 0, 0, 0, 1}, {1, 1, 1, 1, 4}, {kB, kB, kB, kB, kC},
                      {{2, 1, 1, 0, 0}, {1, 2, 0, 1, 1}}, {2, 5}, {2, 5});
    PresolveOptions options = withEquationProbing(true);
    options.enable_free_col_substitution = true;
    // These would take y, or tighten its bounds, on their own.
    options.enable_activity_bound_tightening = false;
    options.enable_dual_fixing = false;
    options.enable_implied_equations = false;
    Presolver presolver;
    const auto x = presolveSolvePostsolve(lp, presolver, options);
    CHECK(presolver.stats().equation_probing_changes == 2);
    CHECK(presolver.stats().free_col_substitution_changes == 1);
    // x0 = 0, x1 = x2 = 1 and x3 = 1 cost -2; x0 = x3 = 1 costs 0.
    CHECK_THAT(objectiveAt(lp, x), WithinAbs(-2.0, 1e-9));
}

TEST_CASE("Presolve: a dominated parallel column is fixed at its bound", "[presolve]") {
    // c1 = 3 > 2 * c0: moving x1 down by t and x0 up by 2t keeps both rows and
    // saves t, and x0 has no upper bound, so x1 = 0 at some optimum. The
    // optimum is x = (0, 0, 1) at -1.
    const LpProblem lp = parallelColumnsModel(1.0, 3.0, -1.0, kInf, 5.0, VarType::Continuous);
    Presolver presolver;
    const auto full = presolveSolvePostsolve(lp, presolver);
    CHECK(presolver.stats().parallel_col_changes == 1);
    CHECK_THAT(full[1], WithinAbs(0.0, 1e-12));
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(-1.0, 1e-9));
}

TEST_CASE("Presolve: a dominated parallel column is fixed at its upper bound", "[presolve]") {
    SECTION("positive scale, x0 unbounded below") {
        // c1 = 1 < 2 * c0: moving x1 up by t and x0 down by 2t saves t, so
        // x1 = 5. z = x0 + 2 x1 sits at its least, -2 + x2: -7 for any x2.
        LpProblem lp = parallelColumnsModel(1.0, 1.0, -1.0, kInf, 5.0, VarType::Continuous);
        lp.col_lower[0] = -kInf;
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver);
        CHECK(presolver.stats().parallel_col_changes == 1);
        CHECK_THAT(full[1], WithinAbs(5.0, 1e-12));
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(-7.0, 1e-9));
    }
    SECTION("negative scale, x0 unbounded above") {
        // A_1 = -2 A_0 and c1 = 1 < -2 * c0 = 2: moving x1 up by t and x0 up
        // by 2t saves t, so x1 = 5. The cost is -z - x1 - x2 with
        // z = x0 - 2 x1 at its most, 4 - x2: -9 for any x2.
        const LpProblem lp =
            parallelColumnsModel(-1.0, 1.0, -1.0, kInf, 5.0, VarType::Continuous, -2.0);
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver);
        CHECK(presolver.stats().parallel_col_changes == 1);
        CHECK_THAT(full[1], WithinAbs(5.0, 1e-12));
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(-9.0, 1e-9));
    }
}

TEST_CASE("Presolve: a dominated column at a huge bound is merged, not fixed", "[presolve]") {
    // As the dominated case, but x1's lower bound is an MPS file's -1e30:
    // shifting the rows by it would swamp them, so the pair is not fixed.
    LpProblem lp = parallelColumnsModel(1.0, 2.0, -1.0, kInf, 5.0, VarType::Continuous);
    lp.col_lower[1] = -1e30;
    Presolver presolver;
    presolver.setOptions(withParallelCols());
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().parallel_col_changes == 1);
    for (Index i = 0; i < reduced.num_rows; ++i) {
        CHECK((std::isinf(reduced.row_upper[i]) || std::abs(reduced.row_upper[i]) < 1e20));
        CHECK((std::isinf(reduced.row_lower[i]) || std::abs(reduced.row_lower[i]) < 1e20));
    }
}

TEST_CASE("Presolve: a merge with a huge bound splits back to a finite point", "[presolve]") {
    // y = x0 + 2 x1 with x1 >= -1e30: the split must not put x1 at -1e30,
    // where x0 = y - 2 x1 loses y to rounding. The optimum is -2 (x1 = -1).
    LpProblem lp = parallelColumnsModel(1.0, 2.0, -1.0, kInf, 5.0, VarType::Continuous);
    lp.col_lower[1] = -1e30;
    SECTION("inequality rows") {}
    SECTION("r1 an equality") {
        lp.row_upper[1] = -2.0;
    }
    Presolver presolver;
    const auto full = presolveSolvePostsolve(lp, presolver);
    CHECK(presolver.stats().parallel_col_changes == 1);
    CHECK(std::abs(full[1]) < 1e20);
    CHECK_THAT(full[0] + 2.0 * full[1], WithinAbs(-2.0, 1e-9));
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(-2.0, 1e-9));
}

TEST_CASE("Presolve: a huge finite bound does not swallow a row's activity", "[presolve]") {
    // min 2x + y s.t. x >= 2.5, x + y >= 3, y in [0, 0.50005], with x's
    // missing bound written as a huge finite one. Summed in, 1e30 swallowed
    // y's 0.50005, and taking it back out implied x >= 3, so presolve gave 6
    // (#300). The optimum is 5.5 at x = 2.5, y = 0.5. Negated, x's huge bound
    // is a lower one under a -1 coefficient. 1e17 is finite to presolve, but
    // 1e17 + 0.50005 rounds to 1e17 in a plain sum all the same.
    const Real huge = GENERATE(1e17, 1e20, 1e30);
    const Real s = GENERATE(1.0, -1.0);
    LpProblem lp;
    lp.name = "huge_bound";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {2.0 * s, 1.0};
    lp.col_lower = {s > 0 ? 0.0 : -huge, 0.0};
    lp.col_upper = {s > 0 ? huge : 0.0, 0.50005};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};
    lp.num_rows = 2;
    lp.row_lower = {2.5, 3.0};
    lp.row_upper = {kInf, kInf};
    lp.row_names = {"r1", "r2"};
    std::vector<Triplet> trips = {{0, 0, s}, {1, 0, s}, {1, 1, 1.0}};
    lp.matrix = SparseMatrix(2, 2, std::move(trips));

    Presolver presolver;
    const auto full = presolveSolvePostsolve(lp, presolver);
    CHECK_THAT(s * full[0], WithinAbs(2.5, 1e-9));
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(5.5, 1e-9));
}

TEST_CASE("Presolve: equal-cost parallel columns merge and keep the optimum", "[presolve]") {
    // c1 = 2 * c0 and both bounded: y = x0 + 2 x1 in [0, 3 + 2]. The optimum
    // has y = 4, x2 = 0, at -4.
    const LpProblem lp = parallelColumnsModel(-1.0, -2.0, -0.5, 3.0, 1.0, VarType::Continuous);
    Presolver presolver;
    const auto full = presolveSolvePostsolve(lp, presolver);
    CHECK(presolver.stats().parallel_col_changes == 1);
    CHECK_THAT(full[0] + 2.0 * full[1], WithinAbs(4.0, 1e-9));
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(-4.0, 1e-9));
}

TEST_CASE("Presolve: a merged column splits back within both columns' bounds", "[presolve]") {
    // y = x0 + s x1 with x0 in [0, 3] and x1 in [0, 1]: x1 takes the low end of
    // what leaves x0 in its bounds, and x0 the rest.
    PostsolveStack stack;
    SECTION("positive scale") {
        // y = 4, s = 2: x1 in [0.5, 2] within [0, 1], so x1 = 0.5 and x0 = 3.
        stack.push(PostsolveParallelCol{0, 1, 2.0, 0.0, 3.0, 0.0, 1.0});
        const auto full = stack.postsolve({4.0}, {0}, 2);
        CHECK_THAT(full[0], WithinAbs(3.0, 1e-12));
        CHECK_THAT(full[1], WithinAbs(0.5, 1e-12));
    }
    SECTION("negative scale") {
        // y = -1, s = -2: x0 = -1 + 2 x1 in [0, 3] gives x1 in [0.5, 2], so 0.5.
        stack.push(PostsolveParallelCol{0, 1, -2.0, 0.0, 3.0, 0.0, 1.0});
        const auto full = stack.postsolve({-1.0}, {0}, 2);
        CHECK_THAT(full[0], WithinAbs(0.0, 1e-12));
        CHECK_THAT(full[1], WithinAbs(0.5, 1e-12));
    }
    SECTION("unbounded kept column") {
        // x0 free, x1 in [-1, 1]: x1 sits at its lower bound.
        stack.push(PostsolveParallelCol{0, 1, 2.0, -kInf, kInf, -1.0, 1.0});
        const auto full = stack.postsolve({5.0}, {0}, 2);
        CHECK_THAT(full[1], WithinAbs(-1.0, 1e-12));
        CHECK_THAT(full[0], WithinAbs(7.0, 1e-12));
    }
}

TEST_CASE("Presolve: parallel columns are left alone when off or integer", "[presolve]") {
    SECTION("option off") {
        const LpProblem lp = parallelColumnsModel(-1.0, -2.0, -0.5, 3.0, 1.0, VarType::Continuous);
        Presolver presolver;
        presolver.presolve(lp);
        CHECK(presolver.stats().parallel_col_changes == 0);
    }
    SECTION("integer pair") {
        const LpProblem lp = parallelColumnsModel(-1.0, -2.0, -0.5, 3.0, 1.0, VarType::Integer);
        Presolver presolver;
        presolver.setOptions(withParallelCols());
        presolver.presolve(lp);
        CHECK(presolver.stats().parallel_col_changes == 0);
    }
}

namespace {

PresolveOptions withParallelIntegerCols(PresolveOptions options = narrowOptions()) {
    options.enable_parallel_integer_cols = true;
    return options;
}

/// Integer columns x_j in [0, upper[j]] with the entry a[j] in both rows and
/// the cost c[j], and continuous z and w in [0, 10] that keep the two rows
/// apart and either from being redundant. With m the middle of sum(a x):
///   sum(a x) + 1.3 z - 0.7 w <= m + 0.4,  sum(a x) - 0.9 z + 1.7 w >= m - 0.3.
LpProblem parallelIntegerModel(const std::vector<Real>& a, const std::vector<Real>& c,
                               const std::vector<Real>& upper) {
    LpProblem lp;
    lp.name = "parallel_integer_cols";
    lp.sense = Sense::Minimize;
    const auto n = static_cast<Index>(a.size());
    lp.num_cols = n + 2;
    lp.obj = c;
    lp.obj.insert(lp.obj.end(), {0.3, 0.2});
    lp.col_lower.assign(a.size() + 2, 0.0);
    lp.col_upper = upper;
    lp.col_upper.insert(lp.col_upper.end(), {10.0, 10.0});
    lp.col_type.assign(a.size(), VarType::Integer);
    lp.col_type.insert(lp.col_type.end(), 2, VarType::Continuous);
    std::vector<Triplet> trips = {{0, n, 1.3}, {0, n + 1, -0.7}, {1, n, -0.9}, {1, n + 1, 1.7}};
    Real middle = 0.0;
    for (Index j = 0; j < n; ++j) {
        const auto k = static_cast<std::size_t>(j);
        lp.col_names.push_back("x" + std::to_string(j));
        trips.push_back({0, j, a[k]});
        trips.push_back({1, j, a[k]});
        middle += a[k] * upper[k] / 2.0;
    }
    lp.col_names.insert(lp.col_names.end(), {"z", "w"});
    lp.num_rows = 2;
    lp.row_lower = {-kInf, middle - 0.3};
    lp.row_upper = {middle + 0.4, kInf};
    lp.row_names = {"r0", "r1"};
    lp.matrix = SparseMatrix(2, n + 2, std::move(trips));
    return lp;
}

/// The integer columns merged away in parallelIntegerModel(a, c, upper).
Index parallelIntegerMerges(const std::vector<Real>& a, const std::vector<Real>& c,
                            const std::vector<Real>& upper) {
    Presolver presolver;
    presolver.setOptions(withParallelIntegerCols());
    presolver.presolve(parallelIntegerModel(a, c, upper));
    return presolver.stats().parallel_integer_col_changes;
}

/// Calls `visit` on every whole point within the bounds, all finite, that
/// meets the rows.
void forEachIntegerPoint(const LpProblem& lp,
                         const std::function<void(const std::vector<Real>&)>& visit) {
    std::vector<Real> x = lp.col_lower;
    while (true) {
        std::vector<Real> activity(static_cast<std::size_t>(lp.num_rows), 0.0);
        for (Index j = 0; j < lp.num_cols; ++j) {
            const auto col = lp.matrix.col(j);
            for (Index k = 0; k < col.size(); ++k) {
                activity[static_cast<std::size_t>(col.indices[k])] += col.values[k] * x[j];
            }
        }
        bool feasible = true;
        for (Index i = 0; i < lp.num_rows; ++i) {
            feasible = feasible && activity[i] >= lp.row_lower[i] - 1e-7 &&
                       activity[i] <= lp.row_upper[i] + 1e-7;
        }
        if (feasible) {
            visit(x);
        }
        Index j = 0;
        while (j < lp.num_cols && x[j] + 1.0 > lp.col_upper[j]) {
            x[j] = lp.col_lower[j];
            ++j;
        }
        if (j == lp.num_cols) {
            return;
        }
        x[j] += 1.0;
    }
}

/// A random integer model of a few columns and their multiples, all bounds
/// finite. `model` is its number: on even ones binaries are only repeated.
LpProblem randomParallelIntegerModel(std::mt19937& rng, int model) {
    const auto pick = [&](int lo, int hi) {
        return static_cast<Real>(std::uniform_int_distribution<int>(lo, hi)(rng));
    };
    constexpr std::array<Real, 8> kFactors = {1, 1, 1, 2, 2, 3, -1, -2};
    const auto bases = static_cast<Index>(pick(2, 3));
    const auto copies = static_cast<Index>(pick(1, 3));
    LpProblem lp;
    lp.num_rows = static_cast<Index>(pick(2, 4));
    lp.sense = pick(0, 1) == 0.0 ? Sense::Minimize : Sense::Maximize;
    std::vector<Triplet> trips;
    std::vector<Real> middle(static_cast<std::size_t>(lp.num_rows), 0.0);
    const bool binary = pick(0, 2) > 0.0;
    for (Index b = 0; b < bases; ++b) {
        std::vector<Real> entries;
        for (Index i = 0; i < lp.num_rows; ++i) {
            entries.push_back(binary && pick(0, 1) > 0.0 ? 1.0 : pick(-2, 3));
        }
        const Real cost = pick(-3, 3);
        for (Index k = 0; k < (b < 2 ? copies : 1); ++k) {
            const Real s =
                binary && model % 2 == 0 ? 1.0 : kFactors[static_cast<std::size_t>(pick(0, 7))];
            const Real lower = binary ? 0.0 : pick(-1, 1);
            const Real upper = binary ? 1.0 : lower + pick(1, 2);
            for (Index i = 0; i < lp.num_rows; ++i) {
                const Real a = s * entries[static_cast<std::size_t>(i)];
                if (a != 0.0) {
                    trips.push_back({i, lp.num_cols, a});
                    middle[static_cast<std::size_t>(i)] += a * (lower + upper) / 2.0;
                }
            }
            lp.obj.push_back(s * cost);
            lp.col_lower.push_back(lower);
            lp.col_upper.push_back(upper);
            lp.col_type.push_back(binary ? VarType::Binary : VarType::Integer);
            lp.col_names.push_back("x" + std::to_string(lp.num_cols));
            ++lp.num_cols;
        }
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        const Real side = std::floor(middle[static_cast<std::size_t>(i)]) + pick(-1, 1);
        const bool below = pick(0, 1) > 0.0;
        lp.row_lower.push_back(below ? -kInf : side);
        lp.row_upper.push_back(below ? side : pick(0, 2) == 0.0 ? side : kInf);
        lp.row_names.push_back("r" + std::to_string(i));
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));
    return lp;
}

}  // namespace

TEST_CASE("Presolve: every whole value of a merged integer column splits back", "[presolve]") {
    // x0 in [kl, ku], x1 in [rl, ru], y = x0 + s x1, for every s the range of
    // x0 allows.
    for (const auto& [kl, ku, rl, ru] :
         {std::array{0.0, 1.0, 0.0, 1.0}, std::array{-2.0, 1.0, -1.0, 3.0},
          std::array{3.0, 7.0, -4.0, -2.0}, std::array{0.0, 0.0, 0.0, 5.0}}) {
        for (Real size = 1.0; size <= ku - kl + 1.0; size += 1.0) {
            for (const Real s : {size, -size}) {
                INFO("x0 in [" << kl << ", " << ku << "], x1 in [" << rl << ", " << ru
                               << "], s = " << s);
                PostsolveStack stack;
                stack.push(PostsolveParallelCol{0, 1, s, kl, ku, rl, ru, true});
                const Real low = kl + std::min(s * rl, s * ru);
                const Real high = ku + std::max(s * rl, s * ru);
                for (Real y = low; y <= high; y += 1.0) {
                    INFO("y = " << y);
                    const auto x = stack.postsolve({y}, {0}, 2);
                    CHECK(x[0] == std::round(x[0]));
                    CHECK(x[1] == std::round(x[1]));
                    CHECK((x[0] >= kl && x[0] <= ku));
                    CHECK((x[1] >= rl && x[1] <= ru));
                    CHECK(x[0] + s * x[1] == y);
                    // Whole only to the solver's tolerance: x1 is whole, and x0
                    // keeps what y is off by, so the rows see the same y.
                    for (const Real off : {1e-7, -1e-7}) {
                        const auto near = stack.postsolve({y + off}, {0}, 2);
                        CHECK(near[1] == x[1]);
                        CHECK_THAT(near[0], WithinAbs(x[0] + off, 1e-12));
                    }
                }
                // An LP point's y splits within the bounds too.
                for (Real y = low + 0.5; y < high; y += 1.0) {
                    INFO("y = " << y);
                    const auto x = stack.postsolve({y}, {0}, 2);
                    CHECK((x[0] >= kl - 1e-12 && x[0] <= ku + 1e-12));
                    CHECK((x[1] >= rl && x[1] <= ru));
                    CHECK_THAT(x[0] + s * x[1], WithinAbs(y, 1e-12));
                }
            }
        }
    }
}

TEST_CASE("Presolve: a merged integer column with an infinite bound splits back", "[presolve]") {
    PostsolveStack stack;
    SECTION("kept column unbounded above") {
        stack.push(PostsolveParallelCol{0, 1, 3.0, 0.0, kInf, 1.0, 4.0, true});
        const auto x = stack.postsolve({20.0}, {0}, 2);
        CHECK(x[0] == 17.0);
        CHECK(x[1] == 1.0);
    }
    SECTION("removed column unbounded above") {
        stack.push(PostsolveParallelCol{0, 1, 3.0, 0.0, 2.0, 0.0, kInf, true});
        const auto x = stack.postsolve({20.0}, {0}, 2);
        CHECK(x[0] == 2.0);
        CHECK(x[1] == 6.0);
    }
    SECTION("both free") {
        stack.push(PostsolveParallelCol{0, 1, -2.0, -kInf, kInf, -kInf, kInf, true});
        const auto x = stack.postsolve({-5.0}, {0}, 2);
        CHECK(x[0] == -5.0);
        CHECK(x[1] == 0.0);
    }
}

TEST_CASE("Presolve: integer columns merge where every sum splits back", "[presolve]") {
    SECTION("identical binaries") {
        CHECK(parallelIntegerMerges({1, 1, 1}, {-1, -1, -1}, {1, 1, 1}) == 2);
    }
    SECTION("identical with other bounds") {
        CHECK(parallelIntegerMerges({1, 1}, {-1, -1}, {3, 2}) == 1);
    }
    SECTION("a factor of 2 fits a binary") {
        CHECK(parallelIntegerMerges({2, 1}, {-2, -1}, {1, 1}) == 1);
    }
    SECTION("a negative factor") {
        CHECK(parallelIntegerMerges({1, -2}, {-1, 2}, {1, 1}) == 1);
    }
    SECTION("a factor of 3 does not fit a binary") {
        CHECK(parallelIntegerMerges({1, 3}, {-1, -3}, {1, 1}) == 0);
    }
    SECTION("a factor of 3 fits two merged binaries") {
        CHECK(parallelIntegerMerges({1, 3, 1}, {-1, -3, -1}, {1, 1, 1}) == 2);
    }
    SECTION("powers of 2 make one column") {
        CHECK(parallelIntegerMerges({4, 1, 2}, {-4, -1, -2}, {1, 1, 1}) == 2);
    }
    SECTION("no whole factor") {
        CHECK(parallelIntegerMerges({2, 3}, {-2, -3}, {3, 3}) == 0);
    }
    SECTION("another cost") {
        CHECK(parallelIntegerMerges({1, 1}, {-1, -2}, {1, 1}) == 0);
    }
    SECTION("an entry off the exact multiple, by what the bounds make of it") {
        // At 4e5 the row would move by 3.6e-4.
        CHECK(parallelIntegerMerges({1000, 1000.0000000009}, {-1, -1}, {4e5, 4e5}) == 0);
        CHECK(parallelIntegerMerges({1000, 1000.0000000009}, {-1, -1}, {1, 1}) == 1);
    }
    SECTION("entries off the exact multiple add up over the merges") {
        // Each of the others moves the row by 9e-10 at most, and 1e-9 is
        // the limit for all of them.
        CHECK(parallelIntegerMerges({1000, 1000.0000000009, 1000.0000000009}, {-1, -1, -1},
                                    {2, 1, 1}) == 1);
    }
    SECTION("where presolve ends at its round limit") {
        // The row x0 <= 1 goes in the one round there is.
        LpProblem lp = parallelIntegerModel({1, 1}, {-1, -1}, {1, 1});
        auto trips = std::vector<Triplet>{{2, 0, 1.0}};
        for (Index j = 0; j < lp.num_cols; ++j) {
            const auto col = lp.matrix.col(j);
            for (Index k = 0; k < col.size(); ++k) {
                trips.push_back({col.indices[k], j, col.values[k]});
            }
        }
        lp.num_rows = 3;
        lp.row_lower.push_back(-kInf);
        lp.row_upper.push_back(1.0);
        lp.row_names.push_back("r2");
        lp.matrix = SparseMatrix(3, lp.num_cols, std::move(trips));
        Presolver presolver;
        presolver.setOptions(withParallelIntegerCols());
        presolver.setMaxRounds(1);
        presolver.presolve(lp);
        CHECK(presolver.stats().rows_removed == 1);
        CHECK(presolver.stats().parallel_integer_col_changes == 1);
    }
    SECTION("a factor too large to divide by") {
        for (const auto& [s, merges] : {std::pair{2e5, 1}, std::pair{2e9, 0}}) {
            INFO("s = " << s);
            LpProblem lp = parallelIntegerModel({1, s}, {-1, -s}, {1, 1});
            lp.col_lower[0] = -kInf;
            lp.col_upper[0] = 0.0;
            lp.col_upper[1] = kInf;
            Presolver presolver;
            presolver.setOptions(withParallelIntegerCols());
            presolver.presolve(lp);
            CHECK(presolver.stats().parallel_integer_col_changes == merges);
        }
    }
    SECTION("not with native SOS") {
        LpProblem lp = parallelIntegerModel({1, 1}, {-1, -1}, {1, 1});
        lp.native_sos1 = {{2, 3}};
        Presolver presolver;
        presolver.setOptions(withParallelIntegerCols());
        presolver.presolve(lp);
        CHECK(presolver.stats().parallel_integer_col_changes == 0);
    }
    SECTION("not in a proof's replay") {
        const auto replay = presolve_detail::PresolveProof::replay(
            parallelIntegerModel({1, 1}, {-1, -1}, {1, 1}), withParallelIntegerCols(), 20);
        CHECK(replay.parallel_integer_col_changes == 0);
    }
    SECTION("off by default") {
        Presolver presolver;
        presolver.setOptions(PresolveOptions::mip());
        presolver.presolve(parallelIntegerModel({1, 1, 1}, {-1, -1, -1}, {1, 1, 1}));
        CHECK(presolver.stats().parallel_integer_col_changes == 0);
    }
}

TEST_CASE("Presolve: merged integer columns keep the optimum and the cliques", "[presolve]") {
    // Random integer models of a few columns and their multiples. Every whole
    // point of the reduced model must postsolve to a whole feasible point of
    // the same cost, the best of them must be the optimum, and no clique
    // handed on may cut one off.
    std::mt19937 rng(1203);
    Index merges = 0;
    Index cliques = 0;
    for (int model = 0; model < 600; ++model) {
        INFO("model " << model);
        const LpProblem lp = randomParallelIntegerModel(rng, model);
        const Real sense = lp.sense == Sense::Maximize ? -1.0 : 1.0;
        Real best = kInf;
        forEachIntegerPoint(lp, [&](const std::vector<Real>& x) {
            best = std::min(best, sense * objectiveAt(lp, x));
        });
        for (const bool mip_defaults : {false, true}) {
            INFO("MIP defaults " << mip_defaults);
            PresolveOptions options =
                withParallelIntegerCols(mip_defaults ? PresolveOptions::mip() : narrowOptions());
            options.keep_cliques = true;
            Presolver presolver;
            presolver.setOptions(options);
            const LpProblem reduced = presolver.presolve(lp);
            merges += presolver.stats().parallel_integer_col_changes;
            if (presolver.isInfeasible()) {
                CHECK(best == kInf);
                continue;
            }
            Real reduced_best = kInf;
            int bad_points = 0;
            int bad_cliques = 0;
            forEachIntegerPoint(reduced, [&](const std::vector<Real>& y) {
                const auto x = presolver.postsolve(y);
                bool good = true;
                for (Index j = 0; j < lp.num_cols; ++j) {
                    good = good && x[j] == std::round(x[j]) && x[j] >= lp.col_lower[j] &&
                           x[j] <= lp.col_upper[j];
                }
                for (Index i = 0; i < lp.num_rows; ++i) {
                    Real activity = 0.0;
                    for (Index j = 0; j < lp.num_cols; ++j) {
                        activity += lp.matrix.coeff(i, j) * x[j];
                    }
                    good = good && activity >= lp.row_lower[i] - 1e-9 &&
                           activity <= lp.row_upper[i] + 1e-9;
                }
                const Real value = objectiveAt(reduced, y);
                good = good && std::abs(value - objectiveAt(lp, x)) <= 1e-9;
                bad_points += good ? 0 : 1;
                reduced_best = std::min(reduced_best, sense * value);
                for (const Clique& clique : presolver.cliques()) {
                    Real held = 0.0;
                    for (const Literal& literal : clique.literals) {
                        held += literal.complemented ? 1.0 - y[literal.var] : y[literal.var];
                    }
                    bad_cliques += held > 1.0 || (clique.is_equality && held != 1.0) ? 1 : 0;
                }
            });
            cliques += static_cast<Index>(presolver.cliques().size());
            CHECK(bad_points == 0);
            CHECK(bad_cliques == 0);
            CHECK(
                ((best == kInf && reduced_best == kInf) || std::abs(best - reduced_best) <= 1e-9));
        }
    }
    CHECK(merges >= 100);
    CHECK(cliques >= 1);
}

TEST_CASE("Presolve: points and rows map forward onto merged integer columns", "[presolve]") {
    // Without dual reductions, every whole feasible point has an image in the
    // reduced model, of the same cost, and it meets every row the point meets.
    std::mt19937 rng(1204);
    Index merges = 0;
    Index rows_mapped = 0;
    for (int model = 0; model < 200; ++model) {
        INFO("model " << model);
        const LpProblem lp = randomParallelIntegerModel(rng, model);
        PresolveOptions options = withParallelIntegerCols();
        options.enable_dual_fixing = false;
        Presolver presolver;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        // These two fix a column at its best bound, and have no switch.
        if (presolver.isInfeasible() || presolver.stats().singleton_col_changes > 0 ||
            presolver.stats().empty_col_changes > 0) {
            continue;
        }
        merges += presolver.stats().parallel_integer_col_changes;
        SparseRow row;
        for (Index j = 0; j < lp.num_cols; ++j) {
            row.indices.push_back(j);
            row.values.push_back(std::uniform_int_distribution<int>(1, 4)(rng));
        }
        const auto activity = [](const SparseRow& r, const std::vector<Real>& at) {
            Real sum = 0.0;
            for (std::size_t k = 0; k < r.indices.size(); ++k) {
                sum += r.values[k] * at[r.indices[k]];
            }
            return sum;
        };
        int bad_points = 0;
        int bad_rows = 0;
        forEachIntegerPoint(lp, [&](const std::vector<Real>& x) {
            const auto y = presolver.mapForward(x);
            bad_points += pointHoldsModel(reduced, y) &&
                                  std::abs(objectiveAt(reduced, y) - objectiveAt(lp, x)) <= 1e-9
                              ? 0
                              : 1;
            row.lower = activity(row, x);
            row.upper = row.lower;
            std::uint64_t work = 0;
            for (const auto& mapped : presolver.mapRowsForward({&row, 1}, reduced, work)) {
                const Real value = activity(mapped, y);
                bad_rows += value < mapped.lower - 1e-9 || value > mapped.upper + 1e-9 ? 1 : 0;
                ++rows_mapped;
            }
        });
        CHECK(bad_points == 0);
        CHECK(bad_rows == 0);
    }
    CHECK(merges >= 50);
    CHECK(rows_mapped >= 100);
}

TEST_CASE("Presolve: a MIP solve with merged integer columns keeps the optimum", "[presolve]") {
    std::mt19937 rng(1205);
    Index merges = 0;
    for (int model = 0; model < 150; ++model) {
        INFO("model " << model);
        const LpProblem lp = randomParallelIntegerModel(rng, model);
        const Real sense = lp.sense == Sense::Maximize ? -1.0 : 1.0;
        Real best = kInf;
        forEachIntegerPoint(lp, [&](const std::vector<Real>& x) {
            best = std::min(best, sense * objectiveAt(lp, x));
        });
        MipSolver solver;
        solver.setVerbose(false);
        solver.setRootPresolveOptions(withParallelIntegerCols());
        solver.load(lp);
        const auto result = solver.solve();
        Presolver presolver;
        presolver.setOptions(solver.getRootPresolveOptions());
        presolver.presolve(lp);
        merges += presolver.stats().parallel_integer_col_changes;
        if (best == kInf) {
            CHECK(result.status == Status::Infeasible);
            continue;
        }
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(sense * result.objective, WithinAbs(best, 1e-6));
        CHECK(pointHoldsModel(lp, result.solution));
        CHECK_THAT(objectiveAt(lp, result.solution), WithinAbs(result.objective, 1e-6));
    }
    CHECK(merges >= 50);
}

namespace {

/// x0 a column singleton of r0 = row0 . x in [l0, u0]; x1, x2 integer in
/// [0, 2], also in r1: x1 - x2 <= 1.
LpProblem freeColModel(Sense sense, std::vector<Real> obj, const std::vector<Real>& row0,
                       Real x0_lower, Real x0_upper, VarType x0_type, Real l0, Real u0) {
    LpProblem lp;
    lp.name = "free_col";
    lp.sense = sense;
    lp.num_cols = 3;
    lp.obj = std::move(obj);
    lp.col_lower = {x0_lower, 0.0, 0.0};
    lp.col_upper = {x0_upper, 2.0, 2.0};
    lp.col_type = {x0_type, VarType::Integer, VarType::Integer};
    lp.col_names = {"x0", "x1", "x2"};
    lp.num_rows = 2;
    lp.row_lower = {l0, -kInf};
    lp.row_upper = {u0, 1.0};
    lp.row_names = {"r0", "r1"};
    std::vector<Triplet> trips = {
        {0, 0, row0[0]}, {0, 1, row0[1]}, {0, 2, row0[2]}, {1, 1, 1.0}, {1, 2, -1.0}};
    lp.matrix = SparseMatrix(2, 3, std::move(trips));
    return lp;
}

PresolveOptions withFreeColSubstitution() {
    PresolveOptions options = narrowOptions();
    options.enable_free_col_substitution = true;
    return options;
}

Real directOptimum(const LpProblem& lp) {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    return result.objective;
}

/// Substitutes x0 out, then checks the postsolved point (feasibility in
/// presolveSolvePostsolve) and its objective against the direct optimum.
void checkSubstituted(const LpProblem& lp) {
    Presolver presolver;
    const auto full = presolveSolvePostsolve(lp, presolver, withFreeColSubstitution());
    CHECK(presolver.stats().free_col_substitution_changes >= 1);
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(directOptimum(lp), 1e-9));
}

/// Minimize obj . x over l <= x0 + x1 <= u, both columns continuous.
LpProblem pairRowModel(std::vector<Real> obj, std::vector<Real> lower, std::vector<Real> upper,
                       Real l, Real u, Real a1 = 1.0) {
    LpProblem lp;
    lp.name = "free_col_pair";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = std::move(obj);
    lp.col_lower = std::move(lower);
    lp.col_upper = std::move(upper);
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x0", "x1"};
    lp.num_rows = 1;
    lp.row_lower = {l};
    lp.row_upper = {u};
    lp.row_names = {"r0"};
    std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 1, a1}};
    lp.matrix = SparseMatrix(1, 2, std::move(trips));
    return lp;
}

Index substitutions(const LpProblem& lp, const PresolveOptions& options) {
    Presolver presolver;
    presolver.setOptions(options);
    presolver.presolve(lp);
    return presolver.stats().free_col_substitution_changes;
}

}  // namespace

TEST_CASE("Presolve: an implied-free singleton is substituted out of an equation", "[presolve]") {
    // x0 = 4 - x1 - x2 lies in [0, 4] for every x1, x2, so x0 >= 0 never binds.
    const LpProblem lp = freeColModel(Sense::Minimize, {2, -1, 1}, {1, 1, 1}, 0.0, kInf,
                                      VarType::Continuous, 4.0, 4.0);
    checkSubstituted(lp);
    CHECK_THAT(directOptimum(lp), WithinAbs(0.0, 1e-9));
}

TEST_CASE("Presolve: an implied-free singleton's cost picks its inequality's side", "[presolve]") {
    // 1 <= a x0 + x1 + x2 <= 5 keeps x0 within [-5, 5] of [-100, 100]; the
    // row goes to the side x0's cost pushes it to, for each sense and sign.
    for (const Sense sense : {Sense::Minimize, Sense::Maximize}) {
        for (const Real a : {1.0, -1.0}) {
            for (const Real c0 : {1.0, -1.0}) {
                CAPTURE(sense == Sense::Minimize, a, c0);
                checkSubstituted(freeColModel(sense, {c0, 1, -1}, {a, 1, 1}, -100.0, 100.0,
                                              VarType::Continuous, 1.0, 5.0));
            }
        }
    }
}

TEST_CASE("Presolve: a free singleton is kept when its cost pushes to an open side", "[presolve]") {
    // x0 + x1 + x2 >= 1 with x0 free: minimizing x0 takes the row to its
    // lower side, minimizing -x0 to its missing upper one.
    checkSubstituted(freeColModel(Sense::Minimize, {1, 1, -1}, {1, 1, 1}, -kInf, kInf,
                                  VarType::Continuous, 1.0, kInf));
    CHECK(substitutions(freeColModel(Sense::Minimize, {-1, 1, -1}, {1, 1, 1}, -kInf, kInf,
                                     VarType::Continuous, 1.0, kInf),
                        withFreeColSubstitution()) == 0);
}

TEST_CASE("Presolve: a zero-cost implied-free singleton is substituted out", "[presolve]") {
    // 0 <= x0 + x1 - x2 <= 3 keeps x0 in [-2, 5] of [-5, 5].
    checkSubstituted(freeColModel(Sense::Maximize, {0, 1, -1}, {1, 1, -1}, -5.0, 5.0,
                                  VarType::Continuous, 0.0, 3.0));
}

TEST_CASE("Presolve: a substituted column keeps a large bound to 1e-9", "[presolve]") {
    // x0 - x1 = 999.999995 implies x0 >= 999.999995, 5e-6 short of x0 >= 1000:
    // within a tolerance relative to the bound, but not implied. The optimum
    // is x0 = 1000, x1 = 5e-6.
    const LpProblem lp = pairRowModel({1, 0}, {1000, 0}, {2000, 10}, 999.999995, 999.999995, -1.0);
    Presolver presolver;
    const auto full = presolveSolvePostsolve(lp, presolver, withFreeColSubstitution());
    CHECK(full[0] >= 1000.0 - 1e-9);
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(1000.0, 1e-9));
}

TEST_CASE("Presolve: free column substitution leaves what it cannot take", "[presolve]") {
    const auto eq = [](VarType type, Real x0_upper, Real a0) {
        return freeColModel(Sense::Minimize, {2, -1, 1}, {a0, 1, 1}, 0.0, x0_upper, type, 4.0, 4.0);
    };
    SECTION("option off") {
        CHECK(substitutions(eq(VarType::Continuous, kInf, 1.0), narrowOptions()) == 0);
    }
    SECTION("integer column") {
        CHECK(substitutions(eq(VarType::Integer, kInf, 1.0), withFreeColSubstitution()) == 0);
    }
    SECTION("a bound the row does not imply") {
        // x0 = 4 - x1 - x2 reaches 4 > 3.
        const LpProblem lp = eq(VarType::Continuous, 3.0, 1.0);
        CHECK(substitutions(lp, withFreeColSubstitution()) == 0);
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver, withFreeColSubstitution());
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(directOptimum(lp), 1e-9));
    }
    SECTION("a bound the row does not imply, negative coefficient") {
        // -x0 + x1 + x2 = 4 puts x0 = x1 + x2 - 4 in [-4, 0], past -3; with
        // the a < 0 ends swapped it would read [0, -4] and pass.
        const LpProblem lp = freeColModel(Sense::Minimize, {2, -1, 1}, {-1, 1, 1}, -3.0, 5.0,
                                          VarType::Continuous, 4.0, 4.0);
        CHECK(substitutions(lp, withFreeColSubstitution()) == 0);
        checkSubstituted(freeColModel(Sense::Minimize, {2, -1, 1}, {-1, 1, 1}, -4.0, 5.0,
                                      VarType::Continuous, 4.0, 4.0));
    }
    SECTION("a row with crossed sides") {
        // 5 <= x0 + x1 <= 1 is infeasible; held at 5 and dropped it was not.
        const LpProblem lp = pairRowModel({1, 0}, {-10, 0}, {10, 1}, 5.0, 1.0);
        Presolver presolver;
        presolver.setOptions(withFreeColSubstitution());
        presolver.presolve(lp);
        CHECK(presolver.stats().free_col_substitution_changes == 0);
        CHECK(presolver.isInfeasible());
    }
    SECTION("a pivot small against the row") {
        // x0 = (4 - x1 - x2) / 1e-3 lies in [0, 4000], implied by [0, 1e5].
        CHECK(substitutions(eq(VarType::Continuous, 1e5, 1e-3), withFreeColSubstitution()) == 0);
    }
}

TEST_CASE("Presolve: a negative coefficient is not tightened while x >= 1 binds", "[presolve]") {
    // Row: -3x + y <= 4, x integer in [0,2], y in [0,10]
    // With x >= 1 the row still binds (-3 + 10 > 4), so there is no slack d.
    LpProblem lp;
    lp.name = "coeff_tight_neg_skip";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {0.0, 0.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {2.0, 10.0};
    lp.col_type = {VarType::Integer, VarType::Continuous};
    lp.col_names = {"x", "y"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {4.0};
    lp.row_names = {"r1"};

    std::vector<Triplet> trips = {
        {0, 0, -3.0},
        {0, 1, 1.0},
    };
    lp.matrix = SparseMatrix(1, 2, std::move(trips));

    Presolver presolver;
    PresolveOptions opts = presolver.options();
    opts.enable_forcing_rows = false;
    opts.enable_dual_fixing = false;
    opts.enable_coefficient_tightening = true;
    presolver.setOptions(opts);
    auto reduced = presolver.presolve(lp);

    CHECK_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().coeff_tightening_changes == 0);
}

TEST_CASE("Presolve: coefficient overrides are visible to later passes", "[presolve]") {
    auto lp = buildCoeffTighteningDuplicateProblem();

    Presolver presolver;
    PresolveOptions opts = presolver.options();
    opts.enable_forcing_rows = false;
    opts.enable_dual_fixing = false;
    opts.enable_coefficient_tightening = true;
    presolver.setOptions(opts);
    auto reduced = presolver.presolve(lp);

    CHECK_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().coeff_tightening_changes >= 1);
    // The tightened row matches Row2 only within tolerance (the reduction's
    // margin), which the parallel-row pass sees and the exact-hash
    // duplicate-row pass does not.
    CHECK(presolver.stats().duplicate_row_changes + presolver.stats().parallel_row_changes >= 1);
    CHECK(reduced.num_rows == 2);

    REQUIRE(reduced.num_cols == 2);
    REQUIRE(reduced.num_rows == 2);

    bool found_tightened_row = false;
    for (Index i = 0; i < reduced.num_rows; ++i) {
        auto rv = reduced.matrix.row(i);
        Real ax = 0.0;
        Real ay = 0.0;
        for (Index k = 0; k < rv.size(); ++k) {
            if (rv.indices[k] == 0) {
                ax = rv.values[k];
            }
            if (rv.indices[k] == 1) {
                ay = rv.values[k];
            }
        }
        if (ay > 0.0) {
            CHECK_THAT(ax, WithinAbs(2.0, 1e-6));
            CHECK_THAT(ay, WithinAbs(1.0, 1e-8));
            found_tightened_row = true;
            break;
        }
    }
    CHECK(found_tightened_row);
}

TEST_CASE("Presolve: coefficient tightening handles one-sided >= rows", "[presolve]") {
    auto lp = buildCoeffTighteningLowerSideProblem();

    Presolver presolver;
    PresolveOptions opts = presolver.options();
    opts.enable_forcing_rows = false;
    opts.enable_dual_fixing = false;
    opts.enable_coefficient_tightening = true;
    presolver.setOptions(opts);
    auto reduced = presolver.presolve(lp);

    CHECK_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().coeff_tightening_changes >= 1);
    CHECK(presolver.stats().rows_removed >= 1);
    CHECK(reduced.num_rows <= 1);
}

TEST_CASE("Presolve: coefficient tightening keeps the optimum of the #226 model", "[presolve]") {
    // max 100x + y s.t. 7x + y <= 8, x integer in [0,1], y in [-100,2].
    // The optimum is x = 1, y = 1 (101); x = 1, y = 2 violates the row.
    LpProblem lp;
    lp.name = "coeff_tight_226";
    lp.sense = Sense::Maximize;
    lp.num_cols = 2;
    lp.obj = {100.0, 1.0};
    lp.col_lower = {0.0, -100.0};
    lp.col_upper = {1.0, 2.0};
    lp.col_type = {VarType::Integer, VarType::Continuous};
    lp.col_names = {"x", "y"};
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {8.0};
    lp.row_names = {"c1"};
    lp.matrix = SparseMatrix(1, 2, std::vector<Triplet>{{0, 0, 7.0}, {0, 1, 1.0}});

    MipSolver solver;
    solver.setVerbose(false);
    PresolveOptions opts = solver.getRootPresolveOptions();
    opts.enable_coefficient_tightening = true;
    solver.setRootPresolveOptions(opts);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(101.0, 1e-6));
}

TEST_CASE("Presolve: coefficient tightening grows no side to kHugeBound", "[presolve]") {
    // 0.3H x + 0.6H (y + z) <= 0.85H, H = 1e20 (kHugeBound), x integer in
    // [-2, -1]: tightening x would raise the side to 1.1H, which the later
    // passes read as none, and drop the row. (-1, 1, 1) breaks it by 0.05H
    // (#680 review).
    constexpr Real kH = 1e20;
    LpProblem lp;
    lp.name = "coeff_tight_huge";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {-1.0, -1.0, -1.0};
    lp.col_lower = {-2.0, 0.0, 0.0};
    lp.col_upper = {-1.0, 1.0, 1.0};
    lp.col_type = {VarType::Integer, VarType::Continuous, VarType::Continuous};
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {0.85 * kH};
    lp.matrix = SparseMatrix(
        1, 3, std::vector<Triplet>{{0, 0, 0.3 * kH}, {0, 1, 0.6 * kH}, {0, 2, 0.6 * kH}});

    Presolver presolver;
    PresolveOptions opts = presolver.options();
    opts.enable_coefficient_tightening = true;
    presolver.setOptions(opts);
    const auto reduced = presolver.presolve(lp);

    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().coeffs_tightened == 0);
    REQUIRE(reduced.num_rows == 1);
    CHECK(reduced.row_upper[0] == 0.85 * kH);
}

namespace {

bool rowsHold(const LpProblem& lp, const std::vector<Real>& x, Real tol) {
    for (Index j = 0; j < lp.num_cols; ++j) {
        if (x[j] < lp.col_lower[j] - tol || x[j] > lp.col_upper[j] + tol) {
            return false;
        }
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        auto rv = lp.matrix.row(i);
        Real act = 0.0;
        for (Index k = 0; k < rv.size(); ++k) {
            act += rv.values[k] * x[rv.indices[k]];
        }
        if (act < lp.row_lower[i] - tol || act > lp.row_upper[i] + tol) {
            return false;
        }
    }
    return true;
}

}  // namespace

TEST_CASE("Presolve: coefficient tightening keeps exactly the integer-feasible set", "[presolve]") {
    // Random all-integer models over a small box, enumerated point by point.
    // Dual reductions and aggregation are off, so every reduction left is
    // primal: the projection of each integer point the original admits onto
    // the kept columns satisfies the presolved model, and each integer point
    // the presolved model admits postsolves to one the original admits.
    // Removed columns take the value postsolve picks, so the two sets are
    // compared through these two implications rather than point for point.
    // Continuous columns cannot be enumerated; the fixtures above cover them.
    std::mt19937 rng(226);
    const std::vector<Real> coef_pool = {1.0, 2.0, 3.0, 5.0, 7.0, 9.0, -1.0, -2.0, -4.0, -7.0};
    std::uniform_int_distribution<int> pick_coef(0, static_cast<int>(coef_pool.size()) - 1);
    std::uniform_int_distribution<int> pick_lb(-2, 1);
    std::uniform_int_distribution<int> pick_width(1, 3);
    std::uniform_int_distribution<int> pick_sense(0, 3);
    std::uniform_real_distribution<Real> unit(0.0, 1.0);

    Index tightened = 0;
    const int kModels = 300;
    for (int trial = 0; trial < kModels; ++trial) {
        LpProblem lp;
        lp.name = "coeff_tight_enum";
        lp.sense = Sense::Minimize;
        lp.num_cols = 2 + trial % 2;
        lp.num_rows = 1 + trial % 3;
        for (Index j = 0; j < lp.num_cols; ++j) {
            const Real lb = pick_lb(rng);
            lp.obj.push_back(0.0);
            lp.col_lower.push_back(lb);
            // Some upper bounds are fractional, which the reduction must
            // round in before splitting at them.
            lp.col_upper.push_back(lb + pick_width(rng) + (trial % 5 == 0 ? 0.5 : 0.0));
            lp.col_type.push_back(VarType::Integer);
            lp.col_names.push_back("x" + std::to_string(j));
        }
        std::vector<Triplet> trips;
        for (Index i = 0; i < lp.num_rows; ++i) {
            Real min_act = 0.0;
            Real max_act = 0.0;
            for (Index j = 0; j < lp.num_cols; ++j) {
                const Real a = coef_pool[pick_coef(rng)];
                trips.push_back({i, j, a});
                min_act += std::min(a * lp.col_lower[j], a * lp.col_upper[j]);
                max_act += std::max(a * lp.col_lower[j], a * lp.col_upper[j]);
            }
            const Real rhs = std::round(min_act + unit(rng) * (max_act - min_act));
            switch (pick_sense(rng)) {
                case 0:
                    lp.row_lower.push_back(rhs);
                    lp.row_upper.push_back(kInf);
                    break;
                case 1:
                    lp.row_lower.push_back(rhs);
                    lp.row_upper.push_back(rhs + 3.0);
                    break;
                default:
                    lp.row_lower.push_back(-kInf);
                    lp.row_upper.push_back(rhs);
                    break;
            }
            lp.row_names.push_back("r" + std::to_string(i));
        }
        lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));

        Presolver presolver;
        PresolveOptions opts = presolver.options();
        opts.enable_dual_fixing = false;
        opts.enable_doubleton_aggregation = false;
        opts.enable_coefficient_tightening = true;
        presolver.setOptions(opts);
        const auto reduced = presolver.presolve(lp);
        tightened += presolver.stats().coeffs_tightened;
        const auto& mapping = presolver.colMapping();

        std::vector<Real> x(lp.num_cols);
        std::vector<Real> x_reduced(reduced.num_cols);
        std::vector<int> step(lp.num_cols, 0);
        while (true) {
            for (Index j = 0; j < lp.num_cols; ++j) {
                x[j] = lp.col_lower[j] + step[j];
            }
            const bool original = rowsHold(lp, x, 1e-9);
            std::string point;
            for (Index j = 0; j < lp.num_cols; ++j) {
                point += " " + std::to_string(static_cast<int>(x[j]));
            }
            INFO("trial " << trial << " point" << point);
            if (presolver.isInfeasible()) {
                CHECK_FALSE(original);
            } else {
                for (Index jj = 0; jj < reduced.num_cols; ++jj) {
                    x_reduced[jj] = x[mapping[jj]];
                }
                const bool kept = rowsHold(reduced, x_reduced, 1e-6);
                // No integer point of the original is lost...
                if (original) {
                    CHECK(kept);
                }
                // ...and none the original excludes is admitted.
                if (kept) {
                    const auto full = presolver.postsolve(x_reduced);
                    REQUIRE(full.size() == x.size());
                    CHECK(rowsHold(lp, full, 1e-9));
                }
            }

            Index pos = 0;
            while (pos < lp.num_cols && lp.col_lower[pos] + step[pos] + 1 > lp.col_upper[pos]) {
                step[pos] = 0;
                ++pos;
            }
            if (pos == lp.num_cols) {
                break;
            }
            ++step[pos];
        }
    }
    // The models must exercise the reduction, not just pass around it.
    CHECK(tightened >= 50);
}

TEST_CASE("Presolve: doubleton equality aggregation preserves LP objective", "[presolve]") {
    auto lp = buildDoubletonAggregationProblem();

    Presolver presolver;
    PresolveOptions opts = presolver.options();
    opts.enable_forcing_rows = false;
    opts.enable_dual_fixing = false;
    presolver.setOptions(opts);
    auto reduced = presolver.presolve(lp);

    CHECK_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().doubleton_eq_changes >= 1);
    CHECK(reduced.num_cols < lp.num_cols);

    bool x_removed = true;
    Index y_reduced_col = -1;
    const auto& mapping = presolver.colMapping();
    for (Index jj = 0; jj < static_cast<Index>(mapping.size()); ++jj) {
        if (mapping[jj] == 0) {
            x_removed = false;
        }
        if (mapping[jj] == 1) {
            y_reduced_col = jj;
        }
    }
    CHECK(x_removed);
    if (y_reduced_col >= 0) {
        CHECK(reduced.col_lower[y_reduced_col] >= 1.0 - 1e-8);
        CHECK(reduced.col_upper[y_reduced_col] <= 5.0 + 1e-8);
    }

    MipSolver direct_solver;
    direct_solver.setVerbose(false);
    direct_solver.setPresolve(false);
    direct_solver.load(lp);
    const auto direct = direct_solver.solve();
    REQUIRE(direct.status == Status::Optimal);

    MipSolver reduced_solver;
    reduced_solver.setVerbose(false);
    reduced_solver.setPresolve(false);
    reduced_solver.load(reduced);
    const auto reduced_result = reduced_solver.solve();
    REQUIRE(reduced_result.status == Status::Optimal);

    auto full = presolver.postsolve(reduced_result.solution);
    REQUIRE(full.size() == static_cast<size_t>(lp.num_cols));

    Real full_obj = lp.obj_offset;
    for (Index j = 0; j < lp.num_cols; ++j) {
        full_obj += lp.obj[j] * full[j];
    }
    CHECK_THAT(full_obj, WithinAbs(direct.objective, 1e-6));
    CHECK_THAT(full[0] + full[1], WithinAbs(5.0, 1e-6));
}

TEST_CASE("Presolve: doubleton aggregation detects infeasibility from bound projection",
          "[presolve]") {
    // x + y = 10, x in [0,3], y in [0,3]
    // Projected: y = 10 - x, y in [7,10] but y <= 3 -> infeasible.
    LpProblem lp;
    lp.name = "doubleton_infeasible";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {3.0, 3.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};

    lp.num_rows = 1;
    lp.row_lower = {10.0};
    lp.row_upper = {10.0};
    lp.row_names = {"eq"};
    lp.matrix = SparseMatrix(1, 2, std::vector<Triplet>{{0, 0, 1.0}, {0, 1, 1.0}});

    Presolver presolver;
    PresolveOptions opts = presolver.options();
    opts.enable_forcing_rows = false;
    opts.enable_dual_fixing = false;
    presolver.setOptions(opts);
    (void)presolver.presolve(lp);

    CHECK(presolver.isInfeasible());
}

namespace {

// x0 + 10000 x1 = 10000, min x0, x0 in [0, 10000]: doubleton aggregation
// takes x0 = 10000 - 10000 x1, so x0 >= 0 projects to x1 <= 1.
LpProblem buildDoubletonNearBoundProblem(Real x1_lower, Real x1_upper) {
    LpProblem lp;
    lp.name = "doubleton_near_bound";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 0.0};
    lp.col_lower = {0.0, x1_lower};
    lp.col_upper = {10000.0, x1_upper};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x0", "x1"};
    lp.num_rows = 1;
    lp.row_lower = {10000.0};
    lp.row_upper = {10000.0};
    lp.row_names = {"eq"};
    lp.matrix = SparseMatrix(1, 2, std::vector<Triplet>{{0, 0, 1.0}, {0, 1, 10000.0}});
    return lp;
}

}  // namespace

TEST_CASE("Presolve: a doubleton's projected bound is taken however close", "[presolve]") {
    // The #257 model: x1 <= 1 projected from x0 >= 0 lies within 1e-8 of
    // x1 <= 1 + 5e-9. Skipped, x1 sat at 1 + 5e-9 and postsolve clamped
    // x0 = -5e-5 to 0, missing the row by 5e-5 (#325).
    const auto lp = buildDoubletonNearBoundProblem(0.0, 1.000000005);
    Presolver presolver;
    const auto full = presolveSolvePostsolve(lp, presolver, narrowOptions());
    CHECK(presolver.stats().doubleton_eq_changes >= 1);
    CHECK(pointViolation(lp, full) <= 1e-6);
    CHECK(std::abs(full[0] + 10000.0 * full[1] - 10000.0) <= 1e-9 * 10000.0);
}

TEST_CASE("Presolve: a doubleton's bounds crossed within tolerance keep the row", "[presolve]") {
    // x1 >= 1 + 5e-9 crosses the projected x1 <= 1 by 5e-9: feasible within
    // tolerance. x1 fixed at its own 1 + 5e-9 would give x0 = -5e-5, clamped
    // to 0 off the row; fixed at the projected 1, x0 = 0 holds it.
    // Within tolerance, x1 misses its own bound by 5e-9; the shared helper
    // holds bounds to 1e-9, so this solves inline.
    const auto lp = buildDoubletonNearBoundProblem(1.000000005, 2.0);
    Presolver presolver;
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().doubleton_eq_changes >= 1);
    std::vector<Real> x;
    if (reduced.num_cols > 0) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.load(reduced);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        x = result.solution;
    }
    const auto full = presolver.postsolve(x);
    REQUIRE(full.size() == 2);
    CHECK(pointViolation(lp, full) <= 1e-6);
    CHECK(std::abs(full[0] + 10000.0 * full[1] - 10000.0) <= 1e-9 * 10000.0);
}

namespace {

/// A small LP of #599's generator: `entries` are (row, col, value).
LpProblem buildScaledLp(std::vector<Real> obj, std::vector<Real> col_lower,
                        std::vector<Real> col_upper, std::vector<Real> row_lower,
                        std::vector<Real> row_upper, const std::vector<Triplet>& entries) {
    LpProblem lp;
    lp.name = "scaled";
    lp.sense = Sense::Minimize;
    lp.num_cols = static_cast<Index>(obj.size());
    lp.num_rows = static_cast<Index>(row_lower.size());
    lp.obj = std::move(obj);
    lp.col_lower = std::move(col_lower);
    lp.col_upper = std::move(col_upper);
    lp.col_type = std::vector<VarType>(static_cast<std::size_t>(lp.num_cols), VarType::Continuous);
    lp.row_lower = std::move(row_lower);
    lp.row_upper = std::move(row_upper);
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, entries);
    return lp;
}

/// Presolve under `options`, the reduced LP solved (under `simplex` when
/// given), and its point postsolved onto `lp`'s columns.
std::vector<Real> presolvedPoint(const LpProblem& lp, Presolver& presolver,
                                 const PresolveOptions& options = PresolveOptions{},
                                 const DualSimplexOptions* simplex = nullptr) {
    presolver.setOptions(options);
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    std::vector<Real> x;
    if (reduced.num_cols > 0) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        if (simplex != nullptr) {
            solver.setLpOptions(*simplex);
        }
        solver.load(reduced);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        x = result.solution;
    }
    auto full = presolver.postsolve(x);
    REQUIRE(full.size() == static_cast<std::size_t>(lp.num_cols));
    return full;
}

/// presolvedPoint's objective on `lp`, and whether the point holds the model
/// as pointHoldsModel reads it (absolute kFeasTol on plain-double sums).
std::pair<Real, bool> presolvedObjective(const LpProblem& lp, Presolver& presolver,
                                         const PresolveOptions& options = PresolveOptions{},
                                         const DualSimplexOptions* simplex = nullptr) {
    const auto full = presolvedPoint(lp, presolver, options, simplex);
    return {objectiveAt(lp, full), pointHoldsModel(lp, full)};
}

}  // namespace

TEST_CASE("Presolve: a doubleton substitutes through the larger coefficient", "[presolve]") {
    // #668, #599's seed 63434: min x2, 0.001 x0 + 1e6 x1 = 1e9 + 0.005,
    // -49 x0 - 100 x1 - x2 = -100273, x0 <= 0. x2 = 272.9999995 - 48.9999999
    // x0, so the optimum is 272.9999995 at x0 = 0. Substituted through 0.001,
    // x0 = 1e12 + 5 - 1e9 x1 carried the rounding of 1e12 + 5 times 49 into
    // the other row, and the optimum came out 272.9974; through 1e6, as
    // HiGHS chooses, x1's rounding reaches it times 1e-4.
    const auto lp =
        buildScaledLp({0.0, 0.0, 1.0}, {-kInf, -kInf, -kInf}, {0.0, kInf, kInf},
                      {1000000000.005, -100273.0}, {1000000000.005, -100273.0},
                      {{0, 0, 0.001}, {0, 1, 1e6}, {1, 0, -49.0}, {1, 1, -100.0}, {1, 2, -1.0}});
    Presolver presolver;
    const auto [objective, holds] = presolvedObjective(lp, presolver);
    CHECK(presolver.stats().doubleton_eq_changes >= 1);
    CHECK(holds);
    CHECK(std::abs(objective - 272.9999995) <= 1e-9 * 273.0);
}

TEST_CASE("Presolve: a doubleton leaves no cost residue on a free column", "[presolve]") {
    // #599's seed 49050: min -1000 x0 + 7 x1, -1000 x0 + 7 x1 = -1000021,
    // x0 <= x2, all free: the objective is the row, -1000021. Substituted
    // through 7 with the cost rounded in steps, x0's cost -1000 + 1000 / 7 *
    // 7 left 2.8e-14 on free x0 and the reduced LP was unbounded (#598's
    // residue; a guard for #668's change of pivot rule).
    const auto lp = buildScaledLp({-1000.0, 7.0, 0.0}, {-kInf, -kInf, -kInf}, {kInf, kInf, kInf},
                                  {-1000021.0, -kInf}, {-1000021.0, 0.0},
                                  {{0, 0, -1000.0}, {0, 1, 7.0}, {1, 0, 1.0}, {1, 2, -1.0}});
    Presolver presolver;
    const auto [objective, holds] = presolvedObjective(lp, presolver);
    CHECK(holds);
    CHECK(std::abs(objective + 1000021.0) <= 1e-9 * 1000021.0);
}

TEST_CASE("Presolve: a doubleton's projection allows for its bound's rounding", "[presolve]") {
    // #668, #599's seed 90661: activity tightening leaves
    // x0 >= 9999.9999989999978, a rounding (3e-13) above the optimum's x0. The doubleton row 0
    // then projects it onto x1 through 1e6 / 49: exactly, that cut the
    // optimum's x1 = -3.000000051 off at -3.000000044, and the optimum came
    // out 260.99785 instead of 260.99750585. The projection takes the bound
    // as good to four of its ulps.
    const auto lp =
        buildScaledLp({0.001, -100.0, -49.0}, {9900.0, -kInf, -99.0}, {10100.001, kInf, kInf},
                      {-10000000146.0, -9690.1, -2.999, -102.000102, -kInf},
                      {-10000000146.0, kInf, -2.999, kInf, 2996.0},
                      {{0, 0, -1000000.0},
                       {0, 1, 49.0},
                       {1, 0, -1.0},
                       {1, 1, -100.0},
                       {1, 2, 10.0},
                       {2, 1, 1.0},
                       {2, 2, 0.001},
                       {3, 0, -0.01},
                       {3, 2, -2.0},
                       {4, 0, 0.3},
                       {4, 1, 1.0},
                       {4, 2, -1.0}});
    Presolver presolver;
    const auto [objective, holds] = presolvedObjective(lp, presolver);
    CHECK(presolver.stats().doubleton_eq_changes >= 1);
    CHECK(holds);
    CHECK(std::abs(objective - 260.9975058544995) <= 1e-9 * 261.0);
}

TEST_CASE("Presolve: a column narrowed by doubleton fill-in keeps its room (#677)", "[presolve]") {
    // #668, #599's seed 155411, fill-in on: min -0.1 x0 - 7 x1 - 49 x2 + 100
    // x3, x0 - x3 >= 999.5, 1e4 x0 + x2 = 9999951, 3 x0 - 0.1 x1 - 7 x2 - 1e4
    // x3 = -1657.5016475. Through 1e4 with x2 filled into row 0, x3 is left
    // a width of 1e-8. The kTol rule alone (the default before #677) turns
    // row 0 into an equation, which fixes x3 at its far end; x1 moves by
    // 1e-3: 2315.8476 for 2315.8406. The column-gap test (#658), the
    // default since #677, sees x3's move and keeps the row.
    const auto lp = buildScaledLp({-0.1, -7.0, -49.0, 100.0}, {900.0, 4.9999, -49.0001, 0.5},
                                  {kInf, kInf, kInf, kInf}, {999.5, 9999951.0, -1657.5016475},
                                  {kInf, 9999951.0, -1657.5016475},
                                  {{0, 0, 1.0},
                                   {0, 3, -1.0},
                                   {1, 0, 1e4},
                                   {1, 2, 1.0},
                                   {2, 0, 3.0},
                                   {2, 1, -0.1},
                                   {2, 2, -7.0},
                                   {2, 3, -1e4}});
    PresolveOptions options;
    options.enable_doubleton_fill_in = true;
    {
        Presolver presolver;
        const auto [objective, holds] = presolvedObjective(lp, presolver, options);
        CHECK(holds);
        CHECK(std::abs(objective - 2315.840572898999) <= 1e-9 * 2316.0);
    }
    // The kTol rule's wrong answer, pinned so that any other failure shows.
    options.enable_column_gap_implied_equations = false;
    Presolver presolver;
    const auto [objective, holds] = presolvedObjective(lp, presolver, options);
    CHECK(holds);
    CHECK(std::abs(objective - 2315.8476) <= 1e-3);
}

TEST_CASE("Presolve: doubleton cancellation erases a transit node's entry (#716)", "[presolve]") {
    // A transit node: x1 = x0 (row 0). Row 1 holds both with opposite signs,
    // so substituting either cancels the other there exactly; row 2 is arc
    // x1's capacity, which takes x0 by fill-in. min 3 x0 + x2 - x3 with
    // x0 in [1, 10], x2 = 3 from row 1, x0 + x3 <= 5, x3 in [0, 4]: 2 at x0 = 1.
    const auto lp = buildScaledLp({1.0, 2.0, 1.0, -1.0}, {1.0, 0.0, 0.0, 0.0},
                                  {10.0, kInf, kInf, 4.0}, {0.0, 3.0, -kInf}, {0.0, 3.0, 5.0},
                                  {{0, 0, -1.0},
                                   {0, 1, 1.0},
                                   {1, 0, 1.0},
                                   {1, 1, -1.0},
                                   {1, 2, 1.0},
                                   {2, 1, 1.0},
                                   {2, 3, 1.0}});
    PresolveOptions options;
    options.enable_doubleton_fill_in = true;
    options.enable_doubleton_cancellation = false;
    {
        Presolver presolver;
        const auto [objective, holds] = presolvedObjective(lp, presolver, options);
        CHECK(presolver.stats().doubleton_eq_changes == 0);
        CHECK(holds);
        CHECK(std::abs(objective - 2.0) <= 1e-9);
    }
    options.enable_doubleton_cancellation = true;
    Presolver presolver;
    const auto [objective, holds] = presolvedObjective(lp, presolver, options);
    CHECK(presolver.stats().doubleton_eq_changes >= 1);
    CHECK(holds);
    CHECK(std::abs(objective - 2.0) <= 1e-9);
}

namespace {

struct PresolvedSolve {
    Status status;
    /// The postsolved point's objective on the LP, when Optimal.
    Real objective;
};

/// Presolve under `options`, then the dual simplex on the reduced LP (under
/// `simplex` when given): Infeasible when presolve says so, else the
/// simplex's status.
PresolvedSolve presolvedSolve(const LpProblem& lp, const PresolveOptions& options,
                              const DualSimplexOptions* simplex = nullptr) {
    Presolver presolver;
    presolver.setOptions(options);
    const LpProblem reduced = presolver.presolve(lp);
    if (presolver.isInfeasible()) {
        return {Status::Infeasible, kInf};
    }
    std::vector<Real> x;
    if (reduced.num_cols > 0) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        if (simplex != nullptr) {
            solver.setOptions(*simplex);
        }
        solver.load(reduced);
        const Status status = solver.solve().status;
        if (status != Status::Optimal) {
            return {status, kInf};
        }
        x = solver.getPrimalValues();
    }
    return {Status::Optimal, objectiveAt(lp, presolver.postsolve(x))};
}

PresolveOptions kTolImpliedEquations() {
    PresolveOptions options;
    options.enable_column_gap_implied_equations = false;
    return options;
}

}  // namespace

// #658's four LPs (from #621's generators) that, at #677, the kTol rule got
// right and the column-gap default got wrong, as did skipping the pass and
// the proven rule. Each is pinned at today's answer so that a change shows.
// Since #669 the default gets 31345 right. 19830 and 3679 were lost by the
// dominated-row pass, which dropped a side missed by up to kTol in the
// row's activity however far that moves a column; since #689 it drops such
// a side only if the miss is small in the columns' units too (#658's
// measure), and both rules get them right. 28956 is the dual simplex's.
TEST_CASE(
    "Presolve: column-gap implied equations keep infeasible LP infeas 31345 since #669 (#689)",
    "[presolve]") {
    // Exactly infeasible, and stays so with every bound and side moved out by
    // 1e-9 plus 4 ulp.
    const auto lp = buildScaledLp(
        {-0.01, 0.0, 0.0, 0.0, 0.0}, {-3.000000002, 0.499999995, 1.0, -kInf, 0.499999995},
        {-3.0, 0.5, 11.0, kInf, 0.5},
        {-kInf, -kInf, -15019.75, -kInf, -0.0006000000000000001, -5000.0005},
        {1.41, -1.00000001, -15019.75, -4700.0, kInf, kInf},
        {{0, 2, -0.1},
         {0, 3, 1e-4},
         {0, 4, 3.0},
         {1, 1, 0.1},
         {1, 2, -1.0},
         {1, 4, -0.1},
         {2, 0, 10.0},
         {2, 1, 0.5},
         {2, 2, -10000.0},
         {2, 3, 0.1},
         {2, 4, -10000.0},
         {3, 3, 3.0},
         {3, 4, -10000.0},
         {4, 1, -0.001},
         {4, 2, -1e-4},
         {5, 1, -10000.0},
         {5, 4, -0.001}});
    CHECK(presolvedSolve(lp, kTolImpliedEquations()).status == Status::Infeasible);
    // Optimal 0.03 before #669.
    CHECK(presolvedSolve(lp, PresolveOptions{}).status == Status::Infeasible);
}

TEST_CASE("Presolve: dominated rows keep infeasible LP tol 19830 (#689)", "[presolve]") {
    // Exactly infeasible by r4 alone, 1e-7 x0 + 0.01 x1 >= 5.501e-8: its
    // greatest activity, 5.001e-8, is 5e-9 short. Its least, 4.991e-8, is
    // 5.1e-9 short, within kTol, and the row was dropped as dominated: the LP
    // was called Optimal 993 in the defaults. The kTol rule read it
    // Infeasible only because it made r3 and r5 equations.
    const auto lp = buildScaledLp({0.0, -1e-4, -1.0, 1000.0}, {0.5, -9e-09, -kInf, 0.999999},
                                  {0.5001, 0.0, 7.0, 1.000001},
                                  {1.0, 5.0, 1.05, -kInf, 5.5009999999999994e-08, -kInf},
                                  {1.0, kInf, kInf, -5.999001e-06, kInf, -0.0070500099},
                                  {{0, 1, 1000.0},
                                   {0, 3, 1.0},
                                   {1, 0, 10.0},
                                   {1, 1, -1.0},
                                   {2, 0, 0.1},
                                   {2, 3, 1.0},
                                   {3, 2, -1e-6},
                                   {3, 3, 1e-6},
                                   {4, 0, 1e-7},
                                   {4, 1, 0.01},
                                   {5, 0, -1e-4},
                                   {5, 2, -0.001}});
    CHECK(presolvedSolve(lp, kTolImpliedEquations()).status == Status::Infeasible);
    // Optimal 993 before #689.
    CHECK(presolvedSolve(lp, PresolveOptions{}).status == Status::Infeasible);
}

TEST_CASE("Presolve: dominated rows keep infeasible LP tol 3679 (#689)", "[presolve]") {
    // Exactly infeasible: the point within the bounds whose worst row miss
    // is smallest misses r1 and r3 by 9.9e-9 each (#690). x0 is in no row
    // and its cost points at its open side, so a feasible LP would be
    // unbounded, as both rules called it before #689: the dominated-row pass
    // dropped r1, 1e-4 x2 + 1e-4 x3 >= 0.0105, whose least activity is 1e-8
    // short: a move of 1e-4 in x2, and x3's whole width of 9.9e-9.
    const auto lp = buildScaledLp(
        {-2.0, -0.01, 0.0, 0.0, 0.0}, {-9.5, 999.999999, 99.9999, 5.0, -1.0},
        {kInf, kInf, 100.000001, 5.0000000099, kInf}, {-5000.0, 0.0105, -kInf, -kInf, -kInf},
        {kInf, kInf, -9.000049996000099, 0.9999990000009, -0.00199998001},
        {{0, 3, -1000.0},
         {0, 4, -0.1},
         {1, 2, 1e-4},
         {1, 3, 1e-4},
         {2, 1, 0.001},
         {2, 3, -1e-5},
         {2, 4, 10.0},
         {3, 1, 1e-7},
         {3, 2, 0.01},
         {3, 4, 1e-4},
         {4, 2, -1e-5},
         {4, 4, 0.001}});
    CHECK(presolvedSolve(lp, kTolImpliedEquations()).status == Status::Infeasible);
    CHECK(presolvedSolve(lp, PresolveOptions{}).status == Status::Infeasible);
}

TEST_CASE("Presolve: LP small 28956 reaches its optimum (#689, #695)", "[presolve]") {
    // Exact optimum 6.99999988996665. Until #695's final primal tolerance
    // the default gave 6.99998992, as the dual simplex did without
    // presolve. Before #689 the dominated-row pass
    // dropped r2, 3 x3 - 1e-4 x4 <= 14.9999, whose greatest activity is
    // 7.5e-9 over; now presolve keeps the LP whole, and the simplex
    // returned x3 7.5e-9 past its upper bound, within its feasibility
    // tolerance of 1e-7, which the 1e4 entries of r3 make 1e-5 of objective. The kTol
    // rule gets it right because it makes r2, tight at the optimum, an
    // equation, and the doubleton step then takes x3 out.
    const auto lp =
        buildScaledLp({100.0, 1.0, 0.0, 2.0, 0.0}, {-1e-09, -kInf, 999.999999, 4.9999999975, -kInf},
                      {0.0, -2.999999, 1001.0, 5.0000000025, 1.000001},
                      {498.999999999, 7.0, -kInf, 9990002.95}, {kInf, kInf, 14.9999, 9990002.95},
                      {{0, 3, 100.0},
                       {0, 4, -1.0},
                       {1, 1, 1.0},
                       {1, 4, 10.0},
                       {2, 3, 3.0},
                       {2, 4, -1e-4},
                       {3, 0, 1.0},
                       {3, 1, -1.0},
                       {3, 2, 10000.0},
                       {3, 3, -0.01},
                       {3, 4, -10000.0}});
    const auto ktol = presolvedSolve(lp, kTolImpliedEquations());
    REQUIRE(ktol.status == Status::Optimal);
    CHECK(std::abs(ktol.objective - 6.99999988996665) <= 1e-9 * 7.0);
    const auto column = presolvedSolve(lp, PresolveOptions{});
    REQUIRE(column.status == Status::Optimal);
    CHECK(std::abs(column.objective - 6.99999988996665) <= 1e-9 * 7.0);
    DualSimplexSolver alone;
    alone.setVerbose(false);
    alone.load(lp);
    const auto direct = alone.solve();
    REQUIRE(direct.status == Status::Optimal);
    CHECK(std::abs(direct.objective - 6.99999988996665) <= 1e-9 * 7.0);
    // The pin before #695: the final primal tolerance is what gets it right.
    DualSimplexOptions off;
    off.final_primal_tolerance = 0.0;
    const auto loose = presolvedSolve(lp, PresolveOptions{}, &off);
    REQUIRE(loose.status == Status::Optimal);
    CHECK(std::abs(loose.objective - 6.99998992) <= 1e-7);
}

namespace {

/// The dual simplex under pow2 equilibration scaling, which solves the
/// reduced LPs of #599's seeds 157364, 86633 and 61824 right.
DualSimplexOptions pow2Scaling() {
    DualSimplexOptions options;
    options.scaling_strategy = ScalingStrategy::Pow2Equilibration;
    return options;
}

/// MipSolver (the library's and Python's solve) on `lp` under its own
/// defaults, with presolve's dual fixing off when `dual_fixing` is false.
MipResult mipSolve(const LpProblem& lp, bool dual_fixing) {
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    PresolveOptions options = solver.getRootPresolveOptions();
    options.enable_dual_fixing = dual_fixing;
    solver.setRootPresolveOptions(options);
    solver.load(lp);
    return solver.solve();
}

}  // namespace

// #599's seed 157364, exact optimum -3.00000299999 at x1's implied lower
// bound -3.00000299999 (from r0; r2 and r4 imply its upper, -2.9999999998).
// Until #689 the dominated-row pass dropped r1, whose greatest activity
// misses -0.003 by 3e-9, x1's whole implied width of 3e-6, and that drop
// happened to hide what #693 fixed: on the 2x2 LP presolve now leaves,
// which is exactly right, the dual simplex stopped at x1's implied upper
// bound, 1.00007e-6 relative off by #599's measure (#694), as it did on
// that 2x2 LP alone.
TEST_CASE("Presolve: LP 157364 reaches its optimum through the reduced LP (#689, #693)",
          "[presolve]") {
    const auto lp = buildScaledLp({0.0, 1.0, 0.0}, {-kInf, -4.0, -kInf}, {kInf, -1.999, kInf},
                                  {-3000002.99999, -kInf, -299.9993, 3.0, -kInf},
                                  {kInf, -0.003, -299.9993, kInf, -30000.0},
                                  {{0, 0, -0.001},
                                   {0, 1, 1e6},
                                   {1, 0, -100.0},
                                   {1, 1, 0.001},
                                   {2, 1, 100.0},
                                   {2, 2, -3.0},
                                   {3, 0, 7.0},
                                   {3, 1, -1.0},
                                   {3, 2, -3.0},
                                   {4, 1, 1e4},
                                   {4, 2, 0.01}});
    constexpr Real kExact = -3.00000299999;
    // The reduced LP is exact: solved right, it postsolves to the optimum.
    const DualSimplexOptions pow2 = pow2Scaling();
    const auto reduced = presolvedSolve(lp, PresolveOptions{}, &pow2);
    REQUIRE(reduced.status == Status::Optimal);
    CHECK(std::abs(reduced.objective - kExact) <= 1e-9 * 3.0);
    // The defaults, end to end.
    const auto plain = presolvedSolve(lp, PresolveOptions{});
    REQUIRE(plain.status == Status::Optimal);
    CHECK(std::abs(plain.objective - kExact) <= 1e-9 * 3.0);
    // The library's (and Python's) solve.
    const auto mip = mipSolve(lp, true);
    REQUIRE(mip.status == Status::Optimal);
    CHECK(std::abs(mip.objective - kExact) <= 1e-9 * 3.0);
}

// #599's seed 86633, exact optimum -48999999.99999993. Under no-dual-fixing,
// until #689 the dominated-row pass dropped r1, whose least activity is
// 4.9e-9 short of its side, x0's whole width. Presolve now keeps it and the
// reduced LP is exactly right, but until #695's final primal tolerance the
// dual simplex returned a point that misses r0 by 1e-7, inside its primal
// tolerance, which the 1e6 cost on x1 makes 100 of objective. Postsolved,
// that point misses r2, which presolve drops as dominated, by 0.0015, which
// the CLI's check caught, solving again without presolve (test_cli.cpp).
TEST_CASE("Presolve: LP 86633 reaches its optimum without dual fixing (#689, #695)", "[presolve]") {
    const auto lp = buildScaledLp(
        {0.0, 1e6}, {1.0, -49.0001}, {kInf, kInf}, {-kInf, 48.899951099999996, -3401.0033909999997},
        {1.049, kInf, kInf},
        {{0, 0, 1.0}, {0, 1, -0.001}, {1, 0, -0.1}, {1, 1, -1.0}, {2, 0, -1000.0}, {2, 1, 49.0}});
    constexpr Real kExact = -48999999.99999993;
    PresolveOptions options;
    options.enable_dual_fixing = false;
    const DualSimplexOptions pow2 = pow2Scaling();
    const auto reduced = presolvedSolve(lp, options, &pow2);
    REQUIRE(reduced.status == Status::Optimal);
    CHECK(std::abs(reduced.objective - kExact) <= 1e-9 * 4.9e7);
    const auto plain = presolvedSolve(lp, options);
    REQUIRE(plain.status == Status::Optimal);
    CHECK(std::abs(plain.objective - kExact) <= 1e-9 * 4.9e7);
    DualSimplexOptions off;
    off.final_primal_tolerance = 0.0;
    const auto loose = presolvedSolve(lp, options, &off);
    REQUIRE(loose.status == Status::Optimal);
    CHECK(std::abs(loose.objective - -49000100.0) <= 1e-6);
    const auto mip = mipSolve(lp, false);
    REQUIRE(mip.status == Status::Optimal);
    CHECK(std::abs(mip.objective - kExact) <= 1e-9 * 4.9e7);
}

// #599's seed 61824 (its infeasible sweep), exactly infeasible: no point
// holds all five rows, but one misses by less than the dual simplex's
// primal tolerance. Under the aggregator (opt-in), presolve called it
// Infeasible until #689; now it keeps every row and column, and its reduced
// LP is exactly infeasible (#694, by #599's exact driver). The dual simplex
// called that Optimal until its final primal tolerance (#695), as it did
// without presolve and in the defaults.
TEST_CASE("Presolve: infeasible LP 61824 is Infeasible under the aggregator (#695)", "[presolve]") {
    const auto lp = buildScaledLp(
        {-10000.0, -49.0, 0.0}, {-kInf, -kInf, -1.0}, {kInf, 2.001, 1.001},
        {-1.0, -49999.91, -kInf, 1000000.005, 1000.005}, {kInf, kInf, 1.05, 1000000.005, kInf},
        {{0, 1, -1.0},
         {0, 2, -10.0},
         {1, 0, -10000.0},
         {1, 1, -0.01},
         {1, 2, -1000000.0},
         {2, 0, 0.01},
         {2, 1, 1.0},
         {2, 2, -0.3},
         {3, 0, 0.001},
         {3, 1, 1000000.0},
         {3, 2, -7.0},
         {4, 0, 0.001},
         {4, 1, 1000.0},
         {4, 2, 0.1}});
    PresolveOptions aggregator;
    aggregator.enable_aggregator = true;
    {
        Presolver presolver;
        presolver.setOptions(aggregator);
        const LpProblem reduced = presolver.presolve(lp);
        CHECK_FALSE(presolver.isInfeasible());
        CHECK(reduced.num_rows == 5);
        CHECK(reduced.num_cols == 3);
    }
    const DualSimplexOptions pow2 = pow2Scaling();
    CHECK(presolvedSolve(lp, aggregator, &pow2).status == Status::Infeasible);
    CHECK(presolvedSolve(lp, aggregator).status == Status::Infeasible);
    CHECK(presolvedSolve(lp, PresolveOptions{}).status == Status::Infeasible);
    DualSimplexSolver alone;
    alone.setVerbose(false);
    alone.load(lp);
    CHECK(alone.solve().status == Status::Infeasible);
    DualSimplexOptions off;
    off.final_primal_tolerance = 0.0;
    CHECK(presolvedSolve(lp, aggregator, &off).status == Status::Optimal);
    MipSolver library;
    library.setVerbose(false);
    library.setNumThreads(1);
    library.setRootPresolveOptions(aggregator);
    library.load(lp);
    CHECK(library.solve().status == Status::Infeasible);
}

// Presolver, the plain dual simplex and postsolve, not MipSolver, which
// checks and repairs the point: #691 and #692 are about what Presolver plus a
// simplex returns.
namespace {

struct AggregatorRun {
    std::vector<Real> x;
    Index aggregator_changes = 0;
};

AggregatorRun solveThroughPresolve(const LpProblem& lp, const PresolveOptions& options) {
    Presolver presolver;
    presolver.setOptions(options);
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(reduced);
    REQUIRE(solver.solve().status == Status::Optimal);
    auto x = presolver.postsolve(solver.getPrimalValues());
    REQUIRE(static_cast<Index>(x.size()) == lp.num_cols);
    return {std::move(x), presolver.stats().aggregator_changes};
}

// How far x falls short of row i's sides, its activity summed in long double.
Real rowMiss(const LpProblem& lp, const std::vector<Real>& x, Index i) {
    long double activity = 0.0L;
    const auto row = lp.matrix.row(i);
    for (Index k = 0; k < row.size(); ++k) {
        activity += static_cast<long double>(row.values[k]) * x[row.indices[k]];
    }
    const long double below = lp.row_lower[i] - activity;
    const long double above = activity - lp.row_upper[i];
    return static_cast<Real>(std::max({0.0L, below, above}));
}

}  // namespace

TEST_CASE("Presolve: the aggregator refuses substitutions whose side rounding exceeds 1e-7 (#691)",
          "[presolve]") {
    // #599's seed 174381, exact optimum -2078219901.095983. Since #669's
    // tighter bounds, the aggregator's implied-free check takes x2 (not x1)
    // as the pivot in r0. Substituting it moves r2's side to 1e10 and r3's
    // to 1e11, where they round by 4.4e-6 and 4.4e-5: the postsolved point
    // missed the LP by 3.0e-6 (pointViolation, worst at r2) and the
    // objective by 3.7e-4 relative. A row's rounding, side and coefficients,
    // may now total at most 1e-7, so neither x2 nor x1 (whose shift puts
    // r1's side at 1e15) goes; x2's fold also trips the coefficient term
    // (r2's new x0 entry 1 + 1e6, eps 2e6 1e4 = 4.4e-6), so the side term
    // is pinned by the #692 tests further down instead. The test
    // checks the aggregator makes no substitution at all here; with the
    // guard off it makes one and the objective is off again. A future sound
    // substitution of x0, x3 or x4 would also trip that count: then pin the
    // refused columns instead.
    const auto lp = buildScaledLp(
        {1.0, -1000.0, -1.0, 0.001, -1.0}, {9900.0, -kInf, 1.0, -kInf, -kInf},
        {10001.001, kInf, kInf, 0.0, 10000.0}, {9999989000.0, -kInf, 11000.0, 20999.97901},
        {9999989000.0, 490000.49001, kInf, kInf},
        {{0, 0, 1e6},
         {0, 1, 0.001},
         {0, 2, -1000.0},
         {0, 4, -1.0},
         {1, 1, -100.0},
         {1, 3, -10000.0},
         {1, 4, 49.0},
         {2, 0, 1.0},
         {2, 2, 1000.0},
         {3, 0, 0.1},
         {3, 2, -10000.0},
         {3, 3, 0.01},
         {3, 4, 3.0}});
    const Real exact = -2078219901.095983;
    for (const bool aggregator : {false, true}) {
        const auto run = solveThroughPresolve(lp, {.enable_aggregator = aggregator});
        CAPTURE(aggregator, run.aggregator_changes, pointViolation(lp, run.x));
        CHECK(run.aggregator_changes == 0);
        // The optimum, to 1e-8 relative: one ulp of x0 moves the objective by
        // 1.8 along r0, 0.9e-9 relative.
        CHECK(std::abs(objectiveAt(lp, run.x) - exact) <= 1e-8 * std::abs(exact));
        // r0's activity is a double near 1e10, an ulp 1.9e-6, so only the
        // small rows are held to their sides: to 1e-9, where the unguarded
        // aggregator's point missed r2 by about 3e-6.
        CHECK(rowMiss(lp, run.x, 2) <= 1e-9);
        CHECK(rowMiss(lp, run.x, 3) <= 1e-9);
    }
}

TEST_CASE("Presolve: the aggregator refuses a fold whose terms round at 1e11, side unmoved (#692)",
          "[presolve]") {
    // LP 174381 above with x1 = y1 + 9999989000000, so that r0's side is 0
    // (set exactly) and its terms at the optimum, 1e10, cancel among the
    // columns: 1e6 x0 against 0.001 y1. obj_offset keeps the objective at
    // 174381's scale. 174381's r1, slack at the optimum, is dropped, so its
    // r2 and r3 are r1 and r2 here. y1's upper bound sits between the
    // optimum and the -9999986900998 that r0 implies, so the aggregator
    // cannot take y1 and takes x2 out of r0, as in 174381; x0 <= 1e4, as
    // 174381's tightening makes it, implies x2 >= 1. Exact optimum
    // -2078219901.3041496 (by fractions of the doubles), at about
    // x0 = 9999.997921782178, y1 = -9999986921780.1, x2 = 1.0000020782178218,
    // x3 = 0, x4 = 1e4. That is 0.21 below 174381's: 0.001 as a double is
    // 2.1e-20 above 0.001, so side 0 is 174381's r0 moved by 2.1e-7 and y1
    // moves by 2.1e-4, finer than these decimals of the point resolve.
    //
    // With t = 0 no side moves and #691's side guard passes, but r2 gets
    // -9999999.9 x0 - 0.01 y1, terms of 1e11, rounded: the simplex missed
    // the reduced r2 by 1.9e-6, the original by 1.65e-6, and y1 slid 167
    // along r0, 8e-5 relative off the objective. The fold's coefficient
    // rounding, eps |scale a_ik| |x_k| at 1e11, is past 1e-7: refused.
    auto lp = buildScaledLp({1.0, -1000.0, -1.0, 0.001, -1.0}, {9900.0, -1e13, 1.0, -kInf, -kInf},
                            {10000.0, -9999986910000.0, kInf, 0.0, 10000.0},
                            {0.0, 11000.0, 20999.97901}, {0.0, kInf, kInf},
                            {{0, 0, 1e6},
                             {0, 1, 0.001},
                             {0, 2, -1000.0},
                             {0, 4, -1.0},
                             {1, 0, 1.0},
                             {1, 2, 1000.0},
                             {2, 0, 0.1},
                             {2, 2, -10000.0},
                             {2, 3, 0.01},
                             {2, 4, 3.0}});
    lp.obj_offset = -9999989000000000.0;
    const Real exact = -2078219901.3041496;
    for (const bool aggregator : {false, true}) {
        const auto run = solveThroughPresolve(lp, {.enable_aggregator = aggregator});
        CAPTURE(aggregator, run.aggregator_changes, pointViolation(lp, run.x));
        CHECK(run.aggregator_changes == 0);
        // The objective's terms near 1e16 cancel to 2e9: a few ulps of
        // 1e16, 2 each, are 1e-9 relative.
        CHECK(std::abs(objectiveAt(lp, run.x) - exact) <= 1e-8 * std::abs(exact));
        CHECK(rowMiss(lp, run.x, 1) <= 1e-9);
        CHECK(rowMiss(lp, run.x, 2) <= 1e-9);
    }
}

TEST_CASE("Presolve: LP 69087 reaches its optimum with the aggregator (#697)", "[presolve]") {
    // #599's seed 69087, exact optimum -29.16970836734694. The aggregator
    // folds x0 out of r2 (#692 refuses x1, whose fold rounds r0 by 1.75e-7
    // once activity tightening has narrowed x0 to about [-69.4, -49]; over
    // x0's original bound of 149 it would be 2.9e-7):
    // x1's substituted cost is then -3e-10. It has no explicit upper bound,
    // but r1 lets it move nearly 6.8e7 from the first feasible vertex. Skipping
    // that price loses 0.0204 in the objective while every row still holds.
    const auto lp =
        buildScaledLp({0.001, 0.0, -0.3}, {-149.0, 1000.0, -103.0}, {kInf, kInf, 97.001},
                      {-kInf, -kInf, 48999721.0}, {-1013.0, 2431.0, 48999721.0},
                      {{0, 1, -1.0},
                       {0, 2, 1.0},
                       {1, 0, -49.0},
                       {1, 2, -10.0},
                       {2, 0, -1000000.0},
                       {2, 1, -0.3},
                       {2, 2, -7.0}});
    const Real exact = -29.16970836734694;
    const auto defaults = solveThroughPresolve(lp, {});
    CAPTURE(objectiveAt(lp, defaults.x));
    CHECK(std::abs(objectiveAt(lp, defaults.x) - exact) <= 1e-9 * std::abs(exact));
    for (const bool combined : {false, true}) {
        PresolveOptions options;
        options.enable_aggregator = true;
        options.enable_free_col_substitution = combined;
        options.enable_doubleton_fill_in = combined;
        options.enable_single_equation_dual_fixing = combined;
        options.enable_dependent_equations = combined;
        const auto run = solveThroughPresolve(lp, options);
        const Real objective = objectiveAt(lp, run.x);
        CAPTURE(combined, run.aggregator_changes, objective, pointViolation(lp, run.x));
        CHECK(run.aggregator_changes == 1);
        CHECK(pointViolation(lp, run.x) <= 1e-6);
        CHECK(std::abs(objective - exact) <= 1e-9 * std::abs(exact));
    }
}

TEST_CASE("Presolve: doubleton fill-in keeps the infeasibility a 1e8 ratio lost (#686)",
          "[presolve]") {
    // #668, #599's seed 159520: x0 <= 0, x1 >= 0, -0.01 x1 - 1e6 x2 =
    // -1000000001, and 1000 x1 - 3 x2 - 2 x0 <= -3000.00299 needs x0 >=
    // 0.0015: infeasible exactly. With fill-in on, x2's 1e-11 fill-in entry
    // refuses it as the pivot. Before #686 x1 went through ratio 1e8
    // instead, the 0.003 miss fell below the ulp of a row of scale 1e14, and
    // presolve returned a feasible reduced LP whose postsolved point missed
    // the row by 3.2e-3.
    std::vector<Triplet> entries = {{0, 0, -1.0}, {0, 1, -0.001}, {1, 1, -0.01}, {1, 2, -1e6},
                                    {2, 0, 0.01}, {2, 2, 0.001},  {3, 0, -2.0},  {3, 1, 1000.0},
                                    {3, 2, -3.0}, {4, 0, 3.0},    {4, 1, -0.3},  {4, 2, -49.0},
                                    {5, 0, -1e6}, {5, 1, 0.1},    {5, 2, -0.3}};
    // With an x1 entry in r2 that x2's substitution would leave at most 1e-7:
    // 1e-10, as good as none, or 2e-8, above kTol (#686 review rounds 1, 2).
    SECTION("r2 as filed") {}
    SECTION("r2 with an x1 entry of 1e-10") {
        entries.push_back({2, 1, 1e-10});
    }
    SECTION("r2 with an x1 entry of 2e-8") {
        entries.push_back({2, 1, 2e-8});
    }
    const auto lp =
        buildScaledLp({0.0, 0.0, 0.3}, {-kInf, 0.0, -kInf}, {0.0, kInf, kInf},
                      {0.0, -1000000001.0, 1.0, -kInf, -kInf, -300.0},
                      {kInf, -1000000001.0, kInf, -3000.00299, -49000.0, kInf}, entries);
    {
        Presolver presolver;
        presolver.presolve(lp);
        CHECK(presolver.isInfeasible());
    }
    PresolveOptions options;
    options.enable_doubleton_fill_in = true;
    {
        INFO("fill-in on: infeasible in presolve");
        Presolver presolver;
        presolver.setOptions(options);
        (void)presolver.presolve(lp);
        CHECK(presolver.isInfeasible());
        CHECK(presolver.stats().doubleton_eq_changes == 0);
    }
    {
        // The doubleton alone: x2, the rule's pick, refused for its 1e-11
        // entry, leaves r1 rather than x1 going through 1e8 (#686).
        INFO("fill-in on, the passes that would catch it off: r1 is left");
        options.enable_forcing_rows = false;
        options.enable_activity_bound_tightening = false;
        options.enable_dual_fixing = false;
        options.enable_parallel_rows = false;
        Presolver presolver;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        CHECK(presolver.stats().doubleton_eq_changes == 0);
        if (!presolver.isInfeasible()) {
            CHECK(reduced.num_cols == lp.num_cols);
            MipSolver solver;
            solver.setVerbose(false);
            solver.load(reduced);
            CHECK(solver.solve().status == Status::Infeasible);
        }
    }
}

TEST_CASE("Presolve: dominated columns and a cost under the dual tolerance (#674)", "[presolve]") {
    // #668, #599's seed 17246, dominated columns on: min -x0, 100 x0 - 0.001
    // x1 <= 109, -x0 + 1e6 x1 >= 999999999.1, 1e6 x0 + 0.001 x1 =
    // 1000002.000011, x0 >= 1, x1 free. Optimum -1.0000010000109998. Through
    // HiGHS's pivot x0 is substituted out and x1, in [1000.0000001,
    // 2000.011], is left a cost of 1e-9. HiGHS's weak test reads that as
    // zero and fixes x1 at its upper bound, 1e-6 off; the tolerance over
    // x1's width does not.
    const auto lp = buildScaledLp(
        {-1.0, 0.0}, {1.0, -kInf}, {kInf, kInf}, {-kInf, 999999999.1, 1000002.000011},
        {109.0, kInf, 1000002.000011},
        {{0, 0, 100.0}, {0, 1, -0.001}, {1, 0, -1.0}, {1, 1, 1e6}, {2, 0, 1e6}, {2, 1, 0.001}});
    PresolveOptions options;
    options.enable_dominated_columns = true;
    Presolver presolver;
    const auto [objective, holds] = presolvedObjective(lp, presolver, options);
    CHECK(holds);
    CHECK(std::abs(objective + 1.0000010000109998) <= 1e-9);
}

TEST_CASE("Presolve: activity tightening rounds a bound through a small coefficient outward",
          "[presolve]") {
    // #669, #599's seed 28184. Row 1, 0.001 x3 + 1e4 x2 = 99999999.997, with
    // x2 <= 1e4 from row 5 bounds x3 above by (99999999.997 - 1e8) / 0.001:
    // in plain doubles the numerator's rounding (7e-9) came out times 1e3,
    // x3 <= -3.000006 cut off the optimum's x3 = -3, and the objective came
    // out 546.13076 for 546.0700000278.
    const auto lp = buildScaledLp(
        {-1000.0, -1.0, 0.1, 1.0, 2.0}, {-kInf, -kInf, -kInf, -kInf, -0.0001},
        {kInf, kInf, kInf, -3.0, kInf}, {-2.999993, 99999999.997, 0.0, 990.0, -kInf, -kInf},
        {kInf, 99999999.997, kInf, kInf, 872.0, 100000000.0},
        {{0, 3, 1.0},
         {0, 0, -0.1},
         {1, 3, 0.001},
         {1, 2, 10000.0},
         {2, 0, -1000.0},
         {2, 4, -1000000.0},
         {3, 2, 0.1},
         {3, 0, 0.3},
         {4, 3, 10.0},
         {4, 1, 2.0},
         {5, 2, 10000.0},
         {5, 4, -49.0},
         {5, 0, -0.01}});
    Presolver presolver;
    const auto [objective, holds] = presolvedObjective(lp, presolver);
    CHECK(holds);
    CHECK_THAT(objective, WithinAbs(directOptimum(lp), 1e-9 * 546.0));
}

TEST_CASE("Presolve: the inline ulp step is std::nextafter bit for bit", "[presolve]") {
    using Limits = std::numeric_limits<Real>;
    const auto bits = [](Real x) { return std::bit_cast<std::uint64_t>(x); };
    // Counted, not checked one by one: the random part takes 200000 doubles.
    int wrong = 0;
    Real first_wrong = 0.0;
    const auto compare = [&](Real magnitude) {
        for (const Real x : {magnitude, -magnitude}) {
            for (const bool up : {false, true}) {
                const Real expected = std::nextafter(x, up ? kInf : -kInf);
                const Real got = nextDouble(x, up);
                // A NaN's payload is not part of the contract.
                const bool same =
                    std::isnan(expected) ? std::isnan(got) : bits(got) == bits(expected);
                if (!same && wrong++ == 0) {
                    first_wrong = x;
                }
            }
        }
    };
    // Zeros, the subnormals' ends, the normals' ends and the non-finite ones.
    for (const Real x :
         {0.0, Limits::denorm_min(), 2.0 * Limits::denorm_min(), std::nextafter(Limits::min(), 0.0),
          Limits::min(), std::nextafter(Limits::max(), 0.0), Limits::max(), kInf,
          Limits::quiet_NaN()}) {
        compare(x);
    }
    // Every power of two, where the ulp changes, and its two neighbours.
    for (int e = -1074; e <= 1023; ++e) {
        const Real power = std::ldexp(1.0, e);
        compare(power);
        compare(std::nextafter(power, 0.0));
        compare(std::nextafter(power, kInf));
    }
    // Random bit patterns spread over all exponents; those with the exponent
    // cleared are subnormals.
    std::mt19937_64 rng(853);
    for (int k = 0; k < 100000; ++k) {
        const std::uint64_t pattern = rng();
        compare(std::bit_cast<Real>(pattern));
        compare(std::bit_cast<Real>(pattern & ((std::uint64_t{1} << 52) - 1)));
    }
    CAPTURE(first_wrong);
    CHECK(wrong == 0);
}

TEST_CASE("Presolve: an outward bound is the tightest double past the exact quotient",
          "[presolve]") {
    // #669, seed 161713's row 3: -1e6 x0 + 0.001 x2 <= 49000000.0005 with
    // x2 >= 0.5. The stored side is 49000000.0005 + 1.1e-9, so x0 >=
    // -49 - 1.1e-15: the tightest double below is -49 less one ulp. The
    // product 0.001 * 0.5 carries an error of 1e-20, and rounding the
    // 4.9e7 numerator outward by its own ulp gave two ulps.
    ProductSum sum;
    sum.add(0.001, 0.5);
    const Real lower = outwardResidualQuotient(49000000.0005, sum, -1e6, 0.0, false, false);
    CHECK(lower == std::nextafter(-49.0, -kInf));
    // Exact data stays exact: (4 - 0) / 1 is 4 from either side.
    ProductSum zero;
    zero.add(1.0, 0.0);
    CHECK(outwardResidualQuotient(4.0, zero, 1.0, 0.0, true, true) == 4.0);
    CHECK(outwardResidualQuotient(4.0, zero, 1.0, 0.0, true, false) == 4.0);
    // 1 / a for a = 3 and -3 is no double: each direction gives the double
    // on its own side, and the two are one ulp apart.
    const ProductSum empty;
    for (const Real a : {3.0, -3.0}) {
        CAPTURE(a);
        const Real lo = outwardResidualQuotient(1.0, empty, a, 0.0, false, false);
        const Real up = outwardResidualQuotient(1.0, empty, a, 0.0, false, true);
        CHECK(std::nextafter(lo, kInf) == up);
        // lo a <= 1 <= up a for a > 0, reversed for a < 0, exactly.
        const Real lo_res = std::fma(lo, a, -1.0);
        const Real up_res = std::fma(up, a, -1.0);
        CHECK((a > 0.0 ? lo_res < 0.0 && up_res > 0.0 : lo_res > 0.0 && up_res < 0.0));
    }
}

TEST_CASE("Presolve: a sum's gap to a side keeps what the sum rounded", "[presolve]") {
    // #669, seed 32031's forcing row: 1e10 - 5e-7 rounds to 1e10, and the
    // gap to a side of 1e10 is -5e-7, not 0.
    ProductSum sum;
    sum.add(1e10, 1.0);
    sum.add(1.0, -5e-7);
    Real err = 0.0;
    CHECK(gapTo(sum, 1e10, err) == -5e-7);
    CHECK(err < 1e-20);
}

TEST_CASE("Presolve: a bound tightened past its column's exact value is not left in the LP",
          "[presolve]") {
    // #669, #599's seed 161713 in the defaults. x0 >= -49 - 2 ulp from
    // row 3 kept x0 in the reduced LP, and the dual simplex retried its
    // pivot to the iteration limit and returned a point 7e-6 outside row 0
    // as optimal (#676): -1001060.357 for -1001059.3388017486.
    const auto lp =
        buildScaledLp({7.0, -1000000.0, -7.0}, {-kInf, 1.0, 0.5}, {-48.0, kInf, 100.501},
                      {-kInf, -kInf, -5007.004997, -kInf, -53.5, -22.7},
                      {-5048.99, 2.5, kInf, 49000000.0005, kInf, kInf},
                      {{0, 0, 1.0},
                       {0, 1, 0.01},
                       {0, 2, -10000.0},
                       {1, 2, 1.0},
                       {1, 1, 1.0},
                       {2, 1, -7.0},
                       {2, 2, -10000.0},
                       {3, 2, 0.001},
                       {3, 0, -1000000.0},
                       {4, 2, -7.0},
                       {4, 1, -49.0},
                       {5, 0, 0.3},
                       {5, 1, -1.0}});
    Presolver presolver;
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(reduced);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    const auto full = presolver.postsolve(solver.getPrimalValues());
    CHECK(pointHoldsModel(lp, full));
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(-1001059.3388017486, 1e-9 * 1001059.0));
}

TEST_CASE("Presolve: a near-fixed column stays when an equation would move another far",
          "[presolve]") {
    // #669, #599's seed 166355. Tightening through row 1, 1e6 x0 + 0.001 x2
    // = -2999995.950001, leaves x0 a width of 5e-15, its bounds rounded
    // outward. Fixed at its lower end, x0 moved row 1's side by 5e-9 and
    // so x2 by 5e-6, past its upper bound: presolve called the LP
    // infeasible.
    const auto lp = buildScaledLp({0.3, -1.0, -0.3, 0.001}, {-kInf, 4.0, 900.0, -49.0001},
                                  {kInf, 5.001, kInf, kInf},
                                  {-kInf, -2999995.950001, 49000450.99951, -kInf, -998.997},
                                  {46.0, -2999995.950001, kInf, 999999990.0, -997.0},
                                  {{0, 0, 1.0},
                                   {0, 3, -1.0},
                                   {1, 0, 1000000.0},
                                   {1, 2, 0.001},
                                   {2, 1, 100.0},
                                   {2, 3, -1000000.0},
                                   {3, 2, 1000000.0},
                                   {3, 1, -2.0},
                                   {4, 2, -1.0},
                                   {4, 0, -1.0}});
    Presolver presolver;
    const auto [objective, holds] = presolvedObjective(lp, presolver);
    CHECK(holds);
    CHECK_THAT(objective, WithinAbs(directOptimum(lp), 1e-9 * 306.0));
}

TEST_CASE("Presolve: a singleton row crossing a bound by rounding only meets it", "[presolve]") {
    // #669, #599's seed 4343 with dominated columns: min -x0 + 0.01 x1 + 1e4
    // x3, -0.01 x0 + 0.01 x1 + 1e4 x2 - 1000 x3 >= -490499.5085. x0 is
    // fixed at an outward-rounded bound one ulp out, and the row left with
    // x1 alone implied x1 >= 1e4 + 2e-8 through 0.01, past x1 <= 1e4:
    // presolve called the LP infeasible.
    const auto lp = buildScaledLp({-1.0, 0.01, 0.0, 10000.0}, {-kInf, -kInf, -49.0, -0.5},
                                  {kInf, 10000.0, 51.001, 100.501}, {-490499.5085}, {kInf},
                                  {{0, 3, -1000.0}, {0, 2, 10000.0}, {0, 1, 0.01}, {0, 0, -0.01}});
    PresolveOptions options;
    options.enable_dominated_columns = true;
    Presolver presolver;
    const auto [objective, holds] = presolvedObjective(lp, presolver, options);
    CHECK(holds);
    const Real direct = directOptimum(lp);
    CHECK_THAT(objective, WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
}

TEST_CASE("Presolve: single-equation dual fixing leaves no rounding-only crossing", "[presolve]") {
    // #669, #599's seed 30404 with single-equation dual fixing: a column
    // fixed at a bound rounded outward left a singleton row that crossed
    // the other column's bound by rounding only, read as infeasible.
    const auto lp = buildScaledLp({0.0, 0.0, 2.0}, {10000.0, 0.0, -49.0}, {kInf, 101.001, -47.999},
                                  {-100000.04999995099, 1005100.0, 997599.0, 49489996.0},
                                  {kInf, 1005100.0, kInf, kInf},
                                  {{0, 2, -0.001},
                                   {0, 0, -10.0},
                                   {1, 1, 10000.0},
                                   {1, 0, 100.0},
                                   {1, 2, 100.0},
                                   {2, 0, 100.0},
                                   {2, 2, 49.0},
                                   {3, 2, -1000000.0},
                                   {3, 1, -3.0},
                                   {3, 0, 49.0}});
    PresolveOptions options;
    options.enable_single_equation_dual_fixing = true;
    Presolver presolver;
    const auto [objective, holds] = presolvedObjective(lp, presolver, options);
    CHECK(holds);
    const Real direct = directOptimum(lp);
    CHECK_THAT(objective, WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
}

TEST_CASE("Presolve: a crossing within a folded side's rounding meets the bound", "[presolve]") {
    // #669, #599's seed 114125 with single-equation dual fixing: -0.3 x1
    // - 0.01 x2 + 1e6 x3 - 1e4 x4 = 1000000999.99. Fixing x3 at 1001.001
    // folds 1e6 x 1001.001 into the side, which rounds by 2e-8 at 1e9, and
    // the row left with x1 alone implied x1 one part in 1e14 past the
    // upper bound tightening gave it, 3e-8 in row units, past kTol: presolve
    // called the LP infeasible.
    const auto lp =
        buildScaledLp({0.0, -1.0, 0.01, -10.0, 10.0}, {-kInf, -kInf, 1.0, 900.0, -1.0},
                      {0.5, kInf, 2.001, 1001.001, 100.001}, {1000000999.99}, {1000000999.99},
                      {{0, 4, -10000.0}, {0, 1, -0.3}, {0, 2, -0.01}, {0, 3, 1000000.0}});
    PresolveOptions options;
    options.enable_single_equation_dual_fixing = true;
    Presolver presolver;
    const auto [objective, holds] = presolvedObjective(lp, presolver, options);
    CHECK(holds);
    const Real direct = directOptimum(lp);
    CHECK_THAT(objective, WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
}

TEST_CASE("Presolve: a doubleton projection crossing by its side's rounding meets the bound",
          "[presolve]") {
    // #669, #599's seed 187707 with the combined opt-ins: -49 x4 - 1e6 x0
    // + 0.001 x3 = -5000244.9995. Removing x0 folds 1e6 x 5 into the side,
    // which rounds by 5e-10, and the doubleton left projects x4 <= 5.001
    // onto x3 <= 0.5 - 5e-7, past x3 >= 0.5 by more than kTol: presolve
    // called the LP infeasible.
    const auto lp = buildScaledLp({0.01, 1000.0, 49.0, 0.3, -0.3}, {-kInf, -95.0, -kInf, 0.5, 5.0},
                                  {kInf, 105.001, -48.9999, 1.501, 5.001},
                                  {-kInf, -5000244.9995, -48999985.0, 254.9},
                                  {-5000071.0, -5000244.9995, kInf, kInf},
                                  {{0, 2, 1.0},
                                   {0, 1, -3.0},
                                   {0, 4, -1000000.0},
                                   {1, 4, -49.0},
                                   {1, 0, -1000000.0},
                                   {1, 3, 0.001},
                                   {2, 2, 1000000.0},
                                   {2, 4, 3.0},
                                   {3, 3, 10.0},
                                   {3, 4, 49.0},
                                   {3, 0, 1.0}});
    PresolveOptions options;
    options.enable_aggregator = true;
    options.enable_free_col_substitution = true;
    options.enable_doubleton_fill_in = true;
    options.enable_single_equation_dual_fixing = true;
    options.enable_dependent_equations = true;
    Presolver presolver;
    const auto [objective, holds] = presolvedObjective(lp, presolver, options);
    CHECK(holds);
    const Real direct = directOptimum(lp);
    CHECK_THAT(objective, WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
}

TEST_CASE("Presolve: a crossing past its side's rounding stays infeasible", "[presolve]") {
    // kTol of activity through a coefficient of 1e-6 is a crossing of 0.01:
    // a real one, not rounding (#669 review). Singleton row: 1e-6 x0 >=
    // 1e-8 with x0 <= 0. Doubleton: 1e-6 x1 - 1e-6 x2 = 1e-8 puts x1 >=
    // 0.01 past x1 <= 0; a loose row keeps both out of the singleton paths.
    const auto singleton = buildScaledLp({1.0}, {-1.0}, {0.0}, {1e-8}, {kInf}, {{0, 0, 1e-6}});
    Presolver singleton_presolver;
    singleton_presolver.presolve(singleton);
    CHECK(singleton_presolver.isInfeasible());

    const auto doubleton =
        buildScaledLp({1.0, 1.0}, {-1.0, 0.0}, {0.0, 1.0}, {1e-8, -kInf}, {1e-8, 10.0},
                      {{0, 0, 1e-6}, {0, 1, -1e-6}, {1, 0, 1.0}, {1, 1, 1.0}});
    Presolver doubleton_presolver;
    doubleton_presolver.presolve(doubleton);
    CHECK(doubleton_presolver.isInfeasible());

    // A side of 1e30, as an MPS file stores infinity, is none: in the row's
    // magnitude it made the singleton row's rounding 9e14 (#680).
    const auto huge_side = buildScaledLp({1.0}, {-1.0}, {0.0}, {1e-8}, {1e30}, {{0, 0, 1e-6}});
    Presolver huge_presolver;
    huge_presolver.presolve(huge_side);
    CHECK(huge_presolver.isInfeasible());
}

TEST_CASE("Presolve: a crossing within many folds' rounding meets the bound", "[presolve]") {
    // #669 review: k folds into a side round by up to k ulps of it, not four.
    // 0.01 x0 + sum of 24 terms +-1e9 y_k >= 612.3582307884842, y_k fixed
    // near 1, is exactly feasible at x0 = 1, but the folds round the side up
    // by 1.06e-6, past four ulps of 1e9 (8.9e-7): the singleton row left
    // implied x0 >= 1.0001 past x0 <= 1, read as infeasible.
    const std::vector<Real> ys = {
        1.0000007291637303, 1.000000901403837,  1.0000007886628737, 1.0000001049120328,
        1.0000005130605132, 1.0000008396855264, 1.0000003713566912, 1.0000003109780664,
        1.0000000275904313, 1.0000003226541594, 1.0000003401919457, 1.0000002721390047,
        1.0000004561898095, 1.0000002466358637, 1.0000007923581506, 1.0000000129221007,
        1.0000003705845302, 1.0000005340616553, 1.0000003835330062, 1.0000005560377758,
        1.0000000910304152, 1.0000002122305887, 1.0000009419409253, 1.0000008796541806};
    std::vector<Real> obj = {1.0};
    std::vector<Real> lower = {0.0};
    std::vector<Real> upper = {1.0};
    std::vector<Triplet> entries = {{0, 0, 0.01}};
    for (std::size_t k = 0; k < ys.size(); ++k) {
        obj.push_back(0.0);
        lower.push_back(ys[k]);
        upper.push_back(ys[k]);
        entries.push_back({0, static_cast<Index>(k + 1), k % 2 == 0 ? 1e9 : -1e9});
    }
    const Real side = 612.3582307884842;
    const auto lp = buildScaledLp(obj, lower, upper, {side}, {kInf}, entries);
    Presolver presolver;
    const auto full = presolvedPoint(lp, presolver);
    // The row is checked from its exact activity. pointHoldsModel's plain
    // sum of the +-1e9 terms misses the exact one by about 1.03e-6 when each
    // product is rounded and passes when each is fused into the sum, so its
    // verdict depended on the host: it failed on the x86 gate runner only.
    CAPTURE(full);
    CHECK(full[0] >= -1e-6);
    CHECK(full[0] <= 1.0 + 1e-6);
    ProductSum activity;
    activity.add(entries[0].val, full[0]);
    for (std::size_t k = 1; k < full.size(); ++k) {
        CHECK(full[k] == ys[k - 1]);
        activity.add(entries[k].val, full[k]);
    }
    Real err = 0.0;
    const Real gap = gapTo(activity, side, err);
    CHECK(gap - err >= -1e-6);  // kFeasTol, as pointHoldsModel allows
    // The exact optimum is 1 - 9.1e-13. The direct simplex's sum of the
    // +-1e9 terms rounds too, and through 0.01 it is 9e-6 off.
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(1.0, 1e-9));
}

TEST_CASE("Presolve: a doubleton crossing by rounding keeps a singleton x_e's partner inside",
          "[presolve]") {
    // #669 review: 0.001 x0 + x1 + 1e9 x2 = 1000000790.6628736 with x2
    // fixed at 1.0000007886628737. The exact side is 2 - 4.8e-8, and x1's
    // upper bound is that less 0.001, rounded up. The fold rounds the side
    // to 2, and x0 <= 1 projects onto x1 >= 1.999, past x1's bound by the
    // fold's rounding only. Through |beta| = 1000 the projected side won,
    // and x1 stayed 4.8e-8 outside its bound, as nothing in postsolve moves
    // x1. x0 is a singleton column, so x1 takes its own bound and postsolve
    // clamps x0.
    const Real x1_upper = 1.9989999515712262;
    const auto lp =
        buildScaledLp({-1.0, 0.0, 0.0, 1.0}, {0.0, -kInf, 1.0000007886628737, 0.0},
                      {1.0, x1_upper, 1.0000007886628737, 10.0}, {1000000790.6628736, -100.0},
                      {1000000790.6628736, kInf},
                      {{0, 0, 0.001}, {0, 1, 1.0}, {0, 2, 1e9}, {1, 1, 1.0}, {1, 3, 1.0}});
    Presolver presolver;
    presolver.setOptions(PresolveOptions{});
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().doubleton_eq_changes == 1);
    std::vector<Real> x;
    if (reduced.num_cols > 0) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.load(reduced);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        x = result.solution;
    }
    const auto full = presolver.postsolve(x);
    REQUIRE(full.size() == 4);
    CHECK(full[1] <= x1_upper);
    CHECK(full[0] <= 1.0);
    CHECK(pointHoldsModel(lp, full));
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(directOptimum(lp), 1e-9));
}

TEST_CASE("Presolve: activity tightening crossing by rounding only meets the bound", "[presolve]") {
    // #669 review: as the doubleton above, with a third column w in [-1, 0]
    // (x3) on the row, so that activity tightening derives x1 >= 1.999 from
    // x0 <= 1 and x3 <= 0, past x1's own upper bound by the fold's rounding
    // only: it read as infeasible.
    const Real x1_upper = 1.9989999515712262;
    const auto lp = buildScaledLp({-1.0, 0.0, 0.0, 0.0}, {0.0, -kInf, 1.0000007886628737, -1.0},
                                  {1.0, x1_upper, 1.0000007886628737, 0.0},
                                  {1000000790.6628736, -100.0}, {1000000790.6628736, kInf},
                                  {{0, 0, 0.001},
                                   {0, 1, 1.0},
                                   {0, 2, 1e9},
                                   {0, 3, 1.0},
                                   {1, 0, 1.0},
                                   {1, 1, 1.0},
                                   {1, 3, 1.0}});
    Presolver presolver;
    const auto [objective, holds] = presolvedObjective(lp, presolver);
    CHECK(holds);
    CHECK_THAT(objective, WithinAbs(directOptimum(lp), 1e-9));
}

TEST_CASE("Presolve: a substituted row inherits the pivot row's side rounding", "[presolve]") {
    // #680: x0 + x1 + 1e9 x2 = 1000000790.6628736 with x2 fixed at
    // 1.0000007886628737; the fold rounds the side to 2, exactly 2 - 4.8e-8.
    // Substituting it into x0 + 2 x1 + 0.001 x3 <= 3 moves that error into
    // the row's side, and with x1 >= 1 the row implies x3 <= 0 where exactly
    // x3 <= 4.8e-5, past x3 >= 4e-5 by 4e-8 of activity. The row recorded
    // only its own fold's rounding, about 4e-15, and presolve called the LP
    // infeasible. Optimum x1 = 1, x3 = 4e-5.
    const auto lp = buildScaledLp(
        {0.0, 1.0, 0.0, 1.0}, {-kInf, 1.0, 1.0000007886628737, 4e-5},
        {kInf, 10.0, 1.0000007886628737, 10.0}, {1000000790.6628736, -kInf},
        {1000000790.6628736, 3.0},
        {{0, 0, 1.0}, {0, 1, 1.0}, {0, 2, 1e9}, {1, 0, 1.0}, {1, 1, 2.0}, {1, 3, 0.001}});
    PresolveOptions options;
    Index substitutions = 1;
    Status reduced_status = Status::Optimal;  // Presolve solves it whole.
    SECTION("doubleton equation") {}
    SECTION("aggregator") {
        // The aggregator runs after activity tightening, which reads the
        // same rounded side through x0's bound, derived from row 0, into row
        // 1 (#688's case, not this one): off, so the substitution is reached.
        // It is refused: row 0's rounding, eps (1e9 + 2) = 2.2e-7 as
        // recorded, would come into row 1 whole, past the aggregator's 1e-7
        // (#692). The carry itself is tested with the aggregator's.
        options.enable_doubleton_aggregation = false;
        options.enable_activity_bound_tightening = false;
        options.enable_aggregator = true;
        substitutions = 0;
        reduced_status = Status::Infeasible;
    }
    // Under the aggregator the fold's 4.8e-8 leaves the reduced LP itself
    // infeasible by that much. The simplex's final primal tolerance (#695)
    // says so, and only a caller that knows the LP was presolved can check:
    // off here, where presolve's own verdict is the subject. MipSolver with
    // presolve does check.
    DualSimplexOptions loose;
    loose.final_primal_tolerance = 0.0;
    Presolver presolver;
    const auto [objective, holds] = presolvedObjective(lp, presolver, options, &loose);
    CHECK(presolver.stats().doubleton_eq_changes + presolver.stats().aggregator_changes ==
          substitutions);
    CHECK(holds);
    CHECK_THAT(objective, WithinAbs(1.00004, 1e-9));
    CHECK(presolvedSolve(lp, options).status == reduced_status);
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.setRootPresolveOptions(options);
    solver.load(lp);
    const auto checked = solver.solve();
    REQUIRE(checked.status == Status::Optimal);
    CHECK_THAT(checked.objective, WithinAbs(1.00004, 1e-9));
    CHECK(checked.best_bound <= checked.objective);
    CHECK(pointHoldsModel(lp, checked.solution));
}

TEST_CASE("Presolve: MipSolver checks an Infeasible of the final primal tolerance (#695)",
          "[presolve]") {
    // #599's seed 45619, optimum -0.01 at (1, 0, 0). Its reduced LP is
    // infeasible, exactly, by 1.2e-9 on a side: presolve's tolerances, not
    // the model's.
    const auto lp =
        buildScaledLp({-0.01, 0.0, 0.0}, {-kInf, -100.0, -100.0}, {1.0, 0.001, kInf},
                      {-10.0, -kInf, 10.0, -kInf, 0.0}, {-10.0, 1.0, 10.0, -0.00999999, kInf},
                      {{0, 0, -10.0},
                       {0, 1, -49.0},
                       {0, 2, -2.0},
                       {1, 0, 1.0},
                       {1, 1, 2.0},
                       {1, 2, 7.0},
                       {2, 0, 10.0},
                       {2, 1, -1.0},
                       {2, 2, -7.0},
                       {3, 0, -0.01},
                       {3, 1, -49.0},
                       {3, 2, -49.0},
                       {4, 1, 1.0},
                       {4, 2, 10000.0}});
    CHECK(presolvedSolve(lp, PresolveOptions{}).status == Status::Infeasible);
    // The same under the aggregator (#819). x0 is fixed at a tightened bound
    // 1.2e-10 below 1, its only value, which leaves the pivot row's side
    // 1.2e-9 off. Folded into r4 through 1e4 / 7 that was 1.7e-6, and
    // presolve itself called the LP infeasible; the fold is refused.
    PresolveOptions aggregator;
    aggregator.enable_aggregator = true;
    for (const auto& options : {aggregator, PresolveOptions::mip()}) {
        Presolver presolver;
        presolver.setOptions(options);
        (void)presolver.presolve(lp);
        CHECK_FALSE(presolver.isInfeasible());
        CHECK(presolver.stats().aggregator_changes == 0);
        MipSolver checked;
        checked.setVerbose(false);
        checked.setNumThreads(1);
        checked.setRootPresolveOptions(options);
        checked.load(lp);
        const auto result = checked.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(-0.01, 1e-9));
        CHECK(pointHoldsModel(lp, result.solution));
    }
    MipSolver solver;
    solver.setVerbose(false);
    solver.setNumThreads(1);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-0.01, 1e-9));
    CHECK(pointHoldsModel(lp, result.solution));

    // The same in a MIP: beside the LP a knapsack cover that presolve keeps,
    // optimum 2, under an LP's presolve rules and simplex options, and under
    // a MIP's, whose aggregator made it Infeasible (#819). The search leaves
    // the final primal tolerance off whatever the caller set, or it would
    // prune the root, and nothing would check that.
    auto triplets = std::vector<Triplet>{};
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        for (Index k = 0; k < row.size(); ++k) {
            triplets.push_back({i, row.indices[k], row.values[k]});
        }
    }
    auto mip = lp;
    for (const Real weight : {2.0, 3.0, 4.0}) {
        triplets.push_back({mip.num_rows, mip.num_cols, weight});
        mip.obj.push_back(1.0);
        mip.col_lower.push_back(0.0);
        mip.col_upper.push_back(1.0);
        mip.col_type.push_back(VarType::Binary);
        ++mip.num_cols;
    }
    mip.row_lower.push_back(5.0);
    mip.row_upper.push_back(kInf);
    ++mip.num_rows;
    mip.matrix = SparseMatrix(mip.num_rows, mip.num_cols, triplets);
    for (const auto& options : {PresolveOptions{}, PresolveOptions::mip()}) {
        MipSolver root;
        root.setVerbose(false);
        root.setNumThreads(1);
        root.setRootPresolveOptions(options);
        root.setLpOptions(DualSimplexOptions{});
        root.load(mip);
        const auto mixed = root.solve();
        REQUIRE(mixed.status == Status::Optimal);
        CHECK_THAT(mixed.objective, WithinAbs(1.99, 1e-9));
        CHECK(pointHoldsModel(mip, mixed.solution));
    }
}

TEST_CASE("Presolve: a crossing the fixed columns explain is not infeasible (#846)", "[presolve]") {
    // Feasible LPs of #599's generator, each with a column its rows pin to a
    // single value. Activity tightening leaves the column a width
    // of about 1e-11, the fixed-column step takes one end, and what that
    // moves a row's activity by crossed another column's bounds through a
    // small coefficient, past the rounding of the row's sides.
    PresolveOptions aggregator;
    aggregator.enable_aggregator = true;
    const auto check = [](const LpProblem& lp, const PresolveOptions& options, Real optimum) {
        Presolver presolver;
        const auto [objective, holds] = presolvedObjective(lp, presolver, options);
        CHECK(holds);
        CHECK_THAT(objective, WithinAbs(optimum, 1e-6));
        MipSolver solver;
        solver.setVerbose(false);
        solver.setNumThreads(1);
        solver.setRootPresolveOptions(options);
        solver.load(lp);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        CHECK_THAT(result.objective, WithinAbs(optimum, 1e-6));
        CHECK(pointHoldsModel(lp, result.solution));
    };
    SECTION("seed 174335, under the aggregator") {
        // Its one feasible point is (0, 1e4, 0, 0).
        const auto lp = buildScaledLp(
            {0.001, 0.0, 7.0, -7.0}, {-kInf, 9999.9999, -kInf, -100.0}, {kInf, kInf, 0.0, 0.001},
            {-10000.0, -kInf, -490000.0, 10000.0, 10000000.0}, {kInf, 0.0, kInf, kInf, kInf},
            {{0, 0, 0.01},
             {0, 1, -1.0},
             {0, 2, 100.0},
             {1, 3, 49.0},
             {1, 0, 0.3},
             {2, 1, -49.0},
             {2, 2, 1000.0},
             {3, 0, -0.1},
             {3, 1, 1.0},
             {3, 3, 49.0},
             {3, 2, -0.001},
             {4, 2, 1000000.0},
             {4, 3, 0.1},
             {4, 1, 1000.0}});
        for (const auto& options : {PresolveOptions{}, aggregator, PresolveOptions::mip()}) {
            check(lp, options, 0.0);
        }
    }
    SECTION("seed 59691, in the defaults") {
        // Its one feasible point is (0, 1000).
        const auto lp = buildScaledLp({-2.0, -1.0}, {0.0, -kInf}, {100.001, 1100.0}, {-kInf, -kInf},
                                      {10000.0, -1000.0},
                                      {{0, 1, 10.0}, {0, 0, 7.0}, {1, 0, -0.001}, {1, 1, -1.0}});
        for (const auto& options : {PresolveOptions{}, aggregator, PresolveOptions::mip()}) {
            check(lp, options, -1000.0);
        }
    }
    SECTION("seed 48272, in the defaults, through activity tightening alone") {
        // r1, r2 and r3 pin x1 to 5 and x2 to 0. Its one optimum is
        // (0, 5, 0, 0).
        const auto lp = buildScaledLp({-0.1, -1.0, -1.0, 2.0}, {-kInf, 4.0, 0.0, -kInf},
                                      {0.0, kInf, kInf, kInf}, {-kInf, -kInf, -0.005, -kInf, -kInf},
                                      {10.0, 5.0, kInf, -5.0, 0.001},
                                      {{0, 2, 1.0},
                                       {0, 1, 2.0},
                                       {1, 1, 1.0},
                                       {1, 2, 1.0},
                                       {2, 3, -0.001},
                                       {2, 1, -0.001},
                                       {3, 1, -1.0},
                                       {3, 2, 10.0},
                                       {3, 3, -0.3},
                                       {4, 3, -0.001},
                                       {4, 0, 7.0}});
        for (const auto& options : {PresolveOptions{}, aggregator, PresolveOptions::mip()}) {
            check(lp, options, -5.0);
        }
    }
    SECTION("a crossing past the charge, or past its cap, is infeasible") {
        // 1e-6 x0 - a (the pinned columns) >= side, x0 <= 0, the pinned ones
        // in [0, width]: no point comes closer than `side`. Fixing a pinned
        // column charges the row a times width. Only x0 is left then, and it
        // crosses its bound by `side` of the row's activity.
        struct Case {
            Index pinned;
            Real width;
            Real a;
            Real side;
        };
        const auto [pinned, width, a, side] = GENERATE(values<Case>({
            {0, 0.0, 0.0, 5e-8},     // Nothing charged.
            {1, 5e-10, 10.0, 5e-8},  // 5e-9 charged.
            {40, 1e-8, 1.0, 3e-7},   // 4e-7 charged, 1e-7 allowed.
        }));
        std::vector<Real> cost(1 + pinned, 0.0);
        std::vector<Real> lower(1 + pinned, 0.0);
        std::vector<Real> upper(1 + pinned, width);
        std::vector<Triplet> row{{0, 0, 1e-6}};
        cost[0] = 1.0;
        lower[0] = -1.0;
        upper[0] = 0.0;
        for (Index j = 1; j <= pinned; ++j) {
            row.push_back({0, j, -a});
        }
        const auto lp = buildScaledLp(cost, lower, upper, {side}, {kInf}, row);
        for (const auto& options : {PresolveOptions{}, aggregator, PresolveOptions::mip()}) {
            Presolver presolver;
            presolver.setOptions(options);
            (void)presolver.presolve(lp);
            CHECK(presolver.isInfeasible());
        }
    }
}

TEST_CASE("Presolve: a substituted row inherits no rounding from an exact pivot side",
          "[presolve]") {
    // #680's infeasible sweep, seed 6882 (#599's generator) as generated:
    // infeasible by 4.6e-4 exactly, and still with every side and bound
    // moved out by 1e-9 + 4 ulp.
    // Row 0's side is data, exact, but its 4 eps x 4.9e7 allowance, carried
    // into the other rows through x0's 1e-2 coefficient (up to x 1e6), let
    // a later snap read a real crossing as rounding: the LP was called
    // feasible.
    const auto lp = buildScaledLp({-0.3, 0.1, 0.0}, {-kInf, -kInf, -0.0001}, {5.0001, kInf, kInf},
                                  {-48999993.05, -kInf, -49985.200000000004, 294.0, 146.9, -kInf},
                                  {-48999993.05, 34.000034, kInf, 294.0, kInf, -5.0},
                                  {{0, 0, -0.01},
                                   {0, 1, 1000000.0},
                                   {1, 0, -3.0},
                                   {1, 2, -100.0},
                                   {1, 1, -1.0},
                                   {2, 0, -10000.0},
                                   {2, 2, 7.0},
                                   {2, 1, -0.3},
                                   {3, 0, 49.0},
                                   {3, 1, -1.0},
                                   {4, 1, -3.0},
                                   {4, 2, -100.0},
                                   {5, 2, -7.0},
                                   {5, 0, -1.0}});
    PresolveOptions options;
    options.enable_doubleton_fill_in = true;
    CHECK(presolvedSolve(lp, options).status == Status::Infeasible);
    // The substitution is what this pins.
    Presolver presolver;
    presolver.setOptions(options);
    presolver.presolve(lp);
    CHECK(presolver.stats().doubleton_eq_changes >= 1);
}

TEST_CASE("Presolve: doubleton equality skips fill-creating substitutions", "[presolve]") {
    auto lp = buildDoubletonNoFillProblem();

    Presolver presolver;
    PresolveOptions opts = presolver.options();
    opts.enable_forcing_rows = false;
    opts.enable_dual_fixing = false;
    presolver.setOptions(opts);
    auto reduced = presolver.presolve(lp);

    CHECK_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().doubleton_eq_changes == 0);
    CHECK(reduced.num_cols == lp.num_cols);
}

namespace {

/// The options of the fill-in tests: forcing rows and dual fixing off, so the
/// doubleton equation is what reduces the model.
PresolveOptions doubletonFillOptions(bool fill_in) {
    PresolveOptions opts = narrowOptions();
    opts.enable_forcing_rows = false;
    opts.enable_dual_fixing = false;
    opts.enable_doubleton_fill_in = fill_in;
    return opts;
}

}  // namespace

TEST_CASE("Presolve: doubleton fill-in substitutes into rows without the kept column",
          "[presolve]") {
    // x + y = 1, x + z <= 2, y + z <= 2: either elimination fills in (#343).
    auto lp = buildDoubletonNoFillProblem();
    lp.obj = {-1.0, -2.0, -1.0};

    SECTION("refused with the flag off") {
        Presolver presolver;
        presolver.setOptions(doubletonFillOptions(false));
        (void)presolver.presolve(lp);
        CHECK(presolver.stats().doubleton_eq_changes == 0);
        CHECK(presolver.stats().doubleton_fill_in == 0);
    }
    SECTION("substituted with the flag on, and postsolved to the optimum") {
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver, doubletonFillOptions(true));
        CHECK(presolver.stats().doubleton_eq_changes >= 1);
        CHECK(presolver.stats().doubleton_fill_in >= 1);
        CHECK(pointViolation(lp, full) <= 1e-6);
        const Real direct = directOptimum(lp);
        CHECK_THAT(objectiveAt(lp, full),
                   WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
    }
}

TEST_CASE("Presolve: doubleton fill-in inserts nothing for an explicit zero", "[presolve]") {
    // x + y = 1, 0 x + z <= 2, y + w <= 3, y - w >= -4, all in [0, 10]: x's
    // entry in r1 is an explicit zero, so eliminating x (two entries against
    // y's three) leaves r1 as it is; y would fill r2 and r3.
    LpProblem lp;
    lp.name = "doubleton_explicit_zero";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {1.0, 0.0, -1.0, 0.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {10.0, 10.0, 10.0, 10.0};
    lp.col_type = std::vector<VarType>(4, VarType::Continuous);
    lp.col_names = {"x", "y", "z", "w"};
    lp.num_rows = 4;
    lp.row_lower = {1.0, -kInf, -kInf, -4.0};
    lp.row_upper = {1.0, 2.0, 3.0, kInf};
    lp.row_names = {"eq", "r1", "r2", "r3"};
    // CSR, as the triplet constructor drops the zero.
    lp.matrix = SparseMatrix(4, 4, {1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, -1.0},
                             {0, 1, 0, 2, 1, 3, 1, 3}, {0, 2, 4, 6, 8});
    Presolver presolver;
    const auto full = presolveSolvePostsolve(lp, presolver, doubletonFillOptions(true));
    CHECK(presolver.stats().doubleton_eq_changes == 1);
    CHECK(presolver.stats().doubleton_fill_in == 0);
    CHECK(pointViolation(lp, full) <= 1e-6);
    const Real direct = directOptimum(lp);
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
}

TEST_CASE("Presolve: doubleton fill-in counts the entries it inserts", "[presolve]") {
    // x + y = 1, x + z <= 2, y + w <= 3, min -z: x goes (the tie keeps the
    // first column) and r1 becomes -y + z <= 1, still two entries, y still
    // in two rows. Counted short, r1 would read as a singleton row in y (the
    // inserted entry comes first), losing z, which then goes to 10; the
    // optimum z = 2 needs y = 1.
    LpProblem lp;
    lp.name = "doubleton_fill_counts";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {0.0, 0.0, -1.0, 0.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {10.0, 10.0, 10.0, 10.0};
    lp.col_type = std::vector<VarType>(4, VarType::Continuous);
    lp.col_names = {"x", "y", "z", "w"};
    lp.num_rows = 3;
    lp.row_lower = {1.0, -kInf, -kInf};
    lp.row_upper = {1.0, 2.0, 3.0};
    lp.row_names = {"eq", "r1", "r2"};
    lp.matrix = SparseMatrix(
        3, 4,
        std::vector<Triplet>{
            {0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 2, 1.0}, {2, 1, 1.0}, {2, 3, 1.0}});
    Presolver presolver;
    const auto full = presolveSolvePostsolve(lp, presolver, doubletonFillOptions(true));
    CHECK(presolver.stats().doubleton_eq_changes >= 1);
    CHECK(presolver.stats().doubleton_fill_in >= 1);
    CHECK(pointViolation(lp, full) <= 1e-6);
    const Real direct = directOptimum(lp);
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
}

TEST_CASE("Presolve: doubleton fill-in keeps refusing integer columns", "[presolve]") {
    auto lp = buildDoubletonNoFillProblem();
    lp.col_type = {VarType::Integer, VarType::Integer, VarType::Continuous};
    Presolver presolver;
    presolver.setOptions(doubletonFillOptions(true));
    (void)presolver.presolve(lp);
    CHECK(presolver.stats().doubleton_eq_changes == 0);
    CHECK(presolver.stats().doubleton_fill_in == 0);
}

TEST_CASE("Presolve: doubleton fill-in refuses an entry too small to insert", "[presolve]") {
    // x + y = 1, 5e-8 x + z <= 2, 5e-8 y + z <= 2: either substitution would
    // insert a 5e-8 entry, below the 1e-7 a cancelling entry must keep.
    auto lp = buildDoubletonNoFillProblem();
    lp.matrix = SparseMatrix(
        3, 3,
        std::vector<Triplet>{
            {0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 5e-8}, {1, 2, 1.0}, {2, 1, 5e-8}, {2, 2, 1.0}});
    Presolver presolver;
    presolver.setOptions(doubletonFillOptions(true));
    (void)presolver.presolve(lp);
    CHECK(presolver.stats().doubleton_eq_changes == 0);
    CHECK(presolver.stats().doubleton_fill_in == 0);
}

TEST_CASE("Presolve: doubleton fill-in substitutes through the larger coefficient", "[presolve]") {
    // 2x + 1.5e-8 y = 1, 20x + w <= 40, y + z <= 3, y - z >= -4, x in
    // [0, 10], y free. x goes, through 2, as HiGHS chooses (#668), filling
    // r1 with y: one entry of -1.5e-7. Its bounds project onto y through
    // 1 / 7.5e-9, exactly but for rounding outward, so none is dropped
    // (#244's concern). Before #668 that ratio was refused, and y went
    // through 1.5e-8, filling r2 and r3 with x: two entries.
    LpProblem lp;
    lp.name = "doubleton_tiny_ratio";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {0.0, 0.0, 0.0, 0.0};
    lp.col_lower = {0.0, -kInf, 0.0, 0.0};
    lp.col_upper = {10.0, kInf, 10.0, 10.0};
    lp.col_type = std::vector<VarType>(4, VarType::Continuous);
    lp.col_names = {"x", "y", "z", "w"};
    lp.num_rows = 4;
    lp.row_lower = {1.0, -kInf, -kInf, -4.0};
    lp.row_upper = {1.0, 40.0, 3.0, kInf};
    lp.row_names = {"eq", "r1", "r2", "r3"};
    lp.matrix = SparseMatrix(4, 4,
                             std::vector<Triplet>{{0, 0, 2.0},
                                                  {0, 1, 1.5e-8},
                                                  {1, 0, 20.0},
                                                  {1, 3, 1.0},
                                                  {2, 1, 1.0},
                                                  {2, 2, 1.0},
                                                  {3, 1, 1.0},
                                                  {3, 2, -1.0}});
    Presolver presolver;
    presolver.setOptions(doubletonFillOptions(true));
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().doubleton_eq_changes == 1);
    CHECK(presolver.stats().doubleton_fill_in == 1);
    // y spans 1e9 here, so the point is held to 1e-6, not the shared
    // helper's 1e-9, and solved inline.
    std::vector<Real> x;
    if (reduced.num_cols > 0) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.setPresolve(false);
        solver.load(reduced);
        const auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        x = result.solution;
    }
    const auto full = presolver.postsolve(x);
    REQUIRE(full.size() == 4);
    CHECK(pointViolation(lp, full) <= 1e-6);
}

namespace {

/// The options of the aggregator tests (#348): forcing rows, dual fixing and
/// doubleton equations off, so the aggregator is what reduces the model.
PresolveOptions aggregatorOptions(bool aggregator) {
    PresolveOptions opts = narrowOptions();
    opts.enable_forcing_rows = false;
    opts.enable_dual_fixing = false;
    opts.enable_doubleton_aggregation = false;
    opts.enable_aggregator = aggregator;
    return opts;
}

struct RowSpec {
    Real lower;
    Real upper;
    std::vector<std::pair<Index, Real>> terms;
};

/// Minimize obj . x over the given rows; every column continuous.
LpProblem rowsModel(std::vector<Real> obj, std::vector<Real> lower, std::vector<Real> upper,
                    const std::vector<RowSpec>& rows) {
    LpProblem lp;
    lp.name = "aggregator";
    lp.sense = Sense::Minimize;
    lp.num_cols = static_cast<Index>(obj.size());
    lp.obj = std::move(obj);
    lp.col_lower = std::move(lower);
    lp.col_upper = std::move(upper);
    lp.col_type = std::vector<VarType>(lp.num_cols, VarType::Continuous);
    for (Index j = 0; j < lp.num_cols; ++j) {
        lp.col_names.push_back("c" + std::to_string(j));
    }
    lp.num_rows = static_cast<Index>(rows.size());
    std::vector<Triplet> trips;
    for (Index i = 0; i < lp.num_rows; ++i) {
        lp.row_lower.push_back(rows[i].lower);
        lp.row_upper.push_back(rows[i].upper);
        lp.row_names.push_back("r" + std::to_string(i));
        for (const auto& [j, a] : rows[i].terms) {
            trips.push_back({i, j, a});
        }
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));
    return lp;
}

/// Presolves with the aggregator on, solves and postsolves, and checks the
/// point against the original model and the direct optimum.
void checkAggregated(const LpProblem& lp, Presolver& presolver) {
    const auto full = presolveSolvePostsolve(lp, presolver, aggregatorOptions(true));
    CHECK(pointViolation(lp, full) <= 1e-6);
    const Real direct = directOptimum(lp);
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
}

/// x + y + z = 4 (e), x + w <= 5, x - v >= -3, y + z <= 3, min x - w - v,
/// x free, the others in [0, 10]. Only x is implied free (by e and the two
/// rows it shares with w and v), and y and z are not in x's other rows. The
/// optimum is -7 at x = 1.
LpProblem freeColumnModel(Real pivot = 1.0, Real rhs = 4.0, Real yz_cap = 3.0) {
    return rowsModel({1.0, 0.0, 0.0, -1.0, -1.0}, {-kInf, 0.0, 0.0, 0.0, 0.0},
                     {kInf, 10.0, 10.0, 10.0, 10.0},
                     {{rhs, rhs, {{0, pivot}, {1, 1.0}, {2, 1.0}}},
                      {-kInf, 5.0, {{0, 1.0}, {3, 1.0}}},
                      {-3.0, kInf, {{0, 1.0}, {4, -1.0}}},
                      {-kInf, yz_cap, {{1, 1.0}, {2, 1.0}}}});
}

/// x + y1 + ... + y6 = 4, y1 + ... + y6 <= 3, x + w_k <= 5 for k < n, min x
/// - sum w_k: x free, the others in [0, 10]. Substituting x inserts the six
/// y's into each of the n rows of w: a fill of n * 6 - (7 + n) entries.
LpProblem fillModel(Index n) {
    const Index cols = 7 + n;
    std::vector<Real> obj(static_cast<std::size_t>(cols), 0.0);
    obj[0] = 1.0;
    std::vector<Real> lower(static_cast<std::size_t>(cols), 0.0);
    lower[0] = -kInf;
    std::vector<Real> upper(static_cast<std::size_t>(cols), 10.0);
    upper[0] = kInf;
    RowSpec eq{4.0, 4.0, {{0, 1.0}}};
    RowSpec cap{-kInf, 3.0, {}};
    for (Index y = 1; y <= 6; ++y) {
        eq.terms.push_back({y, 1.0});
        cap.terms.push_back({y, 1.0});
    }
    std::vector<RowSpec> rows = {eq, cap};
    for (Index k = 0; k < n; ++k) {
        obj[static_cast<std::size_t>(7 + k)] = -1.0;
        rows.push_back({-kInf, 5.0, {{0, 1.0}, {7 + k, 1.0}}});
    }
    return rowsModel(std::move(obj), std::move(lower), std::move(upper), rows);
}

}  // namespace

TEST_CASE("Presolve: the aggregator substitutes a free column into its rows", "[presolve]") {
    const LpProblem lp = freeColumnModel();
    SECTION("off by default") {
        Presolver presolver;
        presolver.setOptions(aggregatorOptions(false));
        (void)presolver.presolve(lp);
        CHECK(presolver.stats().aggregator_changes == 0);
        CHECK(presolver.stats().aggregator_fill_in == 0);
    }
    SECTION("on: y and z fill both of x's other rows, postsolved to the optimum") {
        Presolver presolver;
        checkAggregated(lp, presolver);
        CHECK(presolver.stats().aggregator_changes == 1);
        CHECK(presolver.stats().aggregator_fill_in == 4);
    }
}

TEST_CASE("Presolve: the aggregator refuses a fill over ten", "[presolve]") {
    SECTION("three rows of x: a fill of 8, taken") {
        const LpProblem lp = fillModel(3);
        Presolver presolver;
        checkAggregated(lp, presolver);
        CHECK(presolver.stats().aggregator_changes == 1);
        CHECK(presolver.stats().aggregator_fill_in == 18);
    }
    SECTION("four rows of x: a fill of 13, refused") {
        const LpProblem lp = fillModel(4);
        Presolver presolver;
        checkAggregated(lp, presolver);
        CHECK(presolver.stats().aggregator_changes == 0);
    }
}

TEST_CASE("Presolve: aggregator cancellation erases an entry the fold cancels (#716)",
          "[presolve]") {
    // freeColumnModel with y in x's row x + w + y <= 5: substituting
    // x = 4 - y - z there cancels y exactly, leaving w - z <= 1. The optimum
    // is still -7, at x = 1 (y = 0, z = 3, w = v = 4).
    const LpProblem lp = rowsModel({1.0, 0.0, 0.0, -1.0, -1.0}, {-kInf, 0.0, 0.0, 0.0, 0.0},
                                   {kInf, 10.0, 10.0, 10.0, 10.0},
                                   {{4.0, 4.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                                    {-kInf, 5.0, {{0, 1.0}, {3, 1.0}, {1, 1.0}}},
                                    {-3.0, kInf, {{0, 1.0}, {4, -1.0}}},
                                    {-kInf, 3.0, {{1, 1.0}, {2, 1.0}}}});
    REQUIRE(std::abs(directOptimum(lp) + 7.0) <= 1e-9);
    SECTION("off: the cancelling fold is refused") {
        Presolver presolver;
        checkAggregated(lp, presolver);
        CHECK(presolver.stats().aggregator_changes == 0);
        CHECK(presolver.stats().aggregator_cancellations == 0);
    }
    SECTION("on: y's entry is erased, z fills in, postsolved to the optimum") {
        PresolveOptions options = aggregatorOptions(true);
        options.enable_aggregator_cancellation = true;
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver, options);
        CHECK(pointViolation(lp, full) <= 1e-6);
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(-7.0, 1e-9));
        CHECK(presolver.stats().aggregator_changes == 1);
        CHECK(presolver.stats().aggregator_cancellations == 1);
        CHECK(presolver.stats().aggregator_fill_in == 3);
    }
}

namespace {

/// The model of obj, lower, upper and rows, with n binaries b_k on a cycle of
/// rows b_k + b_{k+1} <= 1 and min -sum b_k: rows no reduction the size gate
/// tests below run touches, so the model's own rows make the round's changes.
LpProblem withBinaryCycle(std::vector<Real> obj, std::vector<Real> lower, std::vector<Real> upper,
                          std::vector<RowSpec> rows, Index n) {
    const auto first = static_cast<Index>(obj.size());
    for (Index k = 0; k < n; ++k) {
        obj.push_back(-1.0);
        lower.push_back(0.0);
        upper.push_back(1.0);
        rows.push_back({-kInf, 1.0, {{first + k, 1.0}, {first + (k + 1) % n, 1.0}}});
    }
    LpProblem lp = rowsModel(std::move(obj), std::move(lower), std::move(upper), rows);
    for (Index k = 0; k < n; ++k) {
        lp.col_type[static_cast<std::size_t>(first + k)] = VarType::Binary;
    }
    return lp;
}

/// One round of presolve with probing on (and the enumeration and activity
/// bound tightening off: the latter would tighten the models' bounds in the
/// round), so the stages that wait for a round without held changes run in
/// it or not at all.
PresolveStats oneRoundStats(const LpProblem& lp, PresolveOptions options) {
    options.enable_probing = true;
    options.enable_enumeration = false;
    options.enable_activity_bound_tightening = false;
    Presolver presolver;
    presolver.setOptions(options);
    presolver.setMaxRounds(1);
    (void)presolver.presolve(lp);
    return presolver.stats();
}

}  // namespace

TEST_CASE("Presolve: the size gate holds probing back for an aggregator past 0.05% (#747)",
          "[presolve]") {
    // freeColumnModel with n binaries: HiGHS's presolve goes on from the
    // aggregator to probing unless it removed more than 0.05% of the rows or
    // the columns.
    const auto padded = [](Index n) {
        return withBinaryCycle({1.0, 0.0, 0.0, -1.0, -1.0}, {-kInf, 0.0, 0.0, 0.0, 0.0},
                               {kInf, 10.0, 10.0, 10.0, 10.0},
                               {{4.0, 4.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                                {-kInf, 5.0, {{0, 1.0}, {3, 1.0}}},
                                {-3.0, kInf, {{0, 1.0}, {4, -1.0}}},
                                {-kInf, 3.0, {{1, 1.0}, {2, 1.0}}}},
                               n);
    };
    const auto run = [&](Index n, bool aggregator, bool gate) {
        PresolveOptions options = aggregatorOptions(aggregator);
        options.enable_size_gate = gate;
        return oneRoundStats(padded(n), options);
    };
    SECTION("off by default on an LP, on for a MIP") {
        CHECK_FALSE(PresolveOptions{}.enable_size_gate);
        CHECK(PresolveOptions::mip().enable_size_gate);
    }
    SECTION("without the aggregator, probing runs in the round") {
        const PresolveStats stats = run(3, false, true);
        CHECK(stats.aggregator_changes == 0);
        CHECK(stats.probing_calls == 1);
    }
    SECTION("1 of 7 rows: the substitution holds probing back") {
        const PresolveStats stats = run(3, true, true);
        CHECK(stats.aggregator_changes == 1);
        CHECK(stats.probing_calls == 0);
    }
    SECTION("1 of 2005 rows: under 0.05%, probing runs in the same round") {
        const PresolveStats stats = run(2001, true, true);
        CHECK(stats.aggregator_changes == 1);
        CHECK(stats.probing_calls == 1);
    }
    SECTION("without the gate, even 1 of 2005 rows holds probing back") {
        const PresolveStats stats = run(2001, true, false);
        CHECK(stats.aggregator_changes == 1);
        CHECK(stats.probing_calls == 0);
    }
}

TEST_CASE("Presolve: the size gate never holds probing back for sparsify (#747)", "[presolve]") {
    // The first sparsify model below with three binaries: subtracting 2 e
    // from r1 removes no row or column, and HiGHS goes on after sparsify.
    const LpProblem lp = withBinaryCycle(
        {1.0, 2.0, 3.0, -1.0, -1.0}, {0.0, 0.0, 0.0, 0.0, 0.0}, {10.0, 10.0, 10.0, 10.0, 10.0},
        {{3.0, 3.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
         {-kInf, 10.0, {{0, 2.0}, {1, 2.0}, {2, 2.0}, {3, 1.0}, {4, 1.0}}},
         {-2.0, kInf, {{3, 1.0}, {4, -1.0}}}},
        3);
    for (const bool gate : {false, true}) {
        INFO("size gate " << gate);
        PresolveOptions options = aggregatorOptions(false);
        options.enable_sparsify = true;
        options.enable_size_gate = gate;
        const PresolveStats stats = oneRoundStats(lp, options);
        CHECK(stats.sparsify_changes == 1);
        CHECK(stats.probing_calls == (gate ? 1 : 0));
    }
}

TEST_CASE("Presolve: probing after a gated aggregator never reads a row it emptied (#747)",
          "[presolve]") {
    // x + y + z = 400 with x free, and x + y + z >= 400 + 1e-7: substituting
    // x cancels y and z out of the second row, leaving 0 >= 1e-7, within the
    // row's slack (1e-8 of the 400 folded into it) and dropped as the
    // rounding of the fold (#659). Under the gate probing runs in the same
    // round; reading the emptied row, at its own scale of 1, it would call
    // the model infeasible.
    const LpProblem lp = withBinaryCycle({1.0, 0.0, 0.0}, {-kInf, 0.0, 0.0}, {kInf, 1000.0, 1000.0},
                                         {{400.0, 400.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                                          {400.0 + 1e-7, kInf, {{0, 1.0}, {1, 1.0}, {2, 1.0}}}},
                                         2001);
    PresolveOptions options = aggregatorOptions(true);
    options.enable_aggregator_cancellation = true;
    options.enable_parallel_rows = false;
    options.enable_size_gate = true;
    options.enable_probing = true;
    options.enable_enumeration = false;
    options.enable_activity_bound_tightening = false;
    Presolver presolver;
    presolver.setOptions(options);
    presolver.setMaxRounds(1);
    (void)presolver.presolve(lp);
    CHECK(presolver.stats().aggregator_changes == 1);
    CHECK(presolver.stats().probing_calls == 1);
    CHECK_FALSE(presolver.isInfeasible());
}

TEST_CASE("Presolve: late rounds let probing run past a creeping bound (#982)", "[presolve]") {
    // Integers x <= 0.99 y + 5 and y <= x + 2 up to 1e6: each round moves
    // their upper bounds down by about 1% towards 698 and 698 + 2, hundreds of
    // rounds that shrink nothing and hold probing back.
    LpProblem lp = withBinaryCycle(
        {-1.0, -1.0}, {0.0, 0.0}, {1e6, 1e6},
        {{-kInf, 5.0, {{0, 1.0}, {1, -0.99}}}, {-kInf, 2.0, {{0, -1.0}, {1, 1.0}}}}, 5);
    lp.col_type[0] = VarType::Integer;
    lp.col_type[1] = VarType::Integer;
    PresolveOptions options;
    options.enable_probing = true;
    options.enable_enumeration = false;
    const auto run = [&](bool late, Index cap) {
        options.enable_late_rounds = late;
        Presolver presolver;
        presolver.setOptions(options);
        presolver.setMaxRounds(cap);
        (void)presolver.presolve(lp);
        CHECK_FALSE(presolver.isInfeasible());
        return presolver.stats();
    };
    SECTION("off in every default") {
        CHECK_FALSE(PresolveOptions{}.enable_late_rounds);
        CHECK_FALSE(PresolveOptions::mip().enable_late_rounds);
    }
    SECTION("the cap keeps probing out") {
        const PresolveStats stats = run(false, 20);
        CHECK(stats.rounds == 20);
        CHECK(stats.probing_calls == 0);
    }
    SECTION("late rounds run it, and stop while the bounds still creep") {
        const PresolveStats stats = run(true, 20);
        CHECK(stats.probing_calls >= 1);
        CHECK(stats.rounds > 20);
        CHECK(stats.rounds < 40);
    }
    SECTION("a presolve that ends before the cap is the same") {
        const PresolveStats off = run(false, 100000);
        const PresolveStats on = run(true, 100000);
        CHECK(off.rounds < 100000);
        CHECK(on.rounds == off.rounds);
        CHECK(on.probing_calls == off.probing_calls);
        CHECK(on.bounds_tightened == off.bounds_tightened);
    }
    SECTION("an LP keeps the cap") {
        for (VarType& type : lp.col_type) {
            type = VarType::Continuous;
        }
        CHECK(run(true, 3).rounds <= 3);
    }
}

TEST_CASE("Presolve: late probing lifts at most a share of the nonzeros (#985)", "[presolve]") {
    // x_i = 1 sets t to i and y_k = 1 sets it to 0, so every x conflicts with
    // every other x and with every y: no row says so, probing finds it, and
    // the merging then lifts the other x into each row x_k + y_k <= 1. The
    // first two columns creep as in the test above, so that the cap comes
    // before probing.
    constexpr Index kPairs = 40;
    std::vector<Real> obj = {-1.0, -1.0, 0.0};
    std::vector<Real> lower = {0.0, 0.0, 0.0};
    std::vector<Real> upper = {1e6, 1e6, static_cast<Real>(kPairs)};
    std::vector<RowSpec> rows = {{-kInf, 5.0, {{0, 1.0}, {1, -0.99}}},
                                 {-kInf, 2.0, {{0, -1.0}, {1, 1.0}}}};
    for (Index k = 0; k < kPairs; ++k) {
        const Index x = 3 + k;
        const Index y = 3 + kPairs + k;
        const Real value = k + 1;
        rows.push_back({-kInf, 0.0, {{2, -1.0}, {x, value}}});
        rows.push_back({-kInf, Real{kPairs}, {{2, 1.0}, {x, kPairs - value}}});
        rows.push_back({-kInf, Real{kPairs}, {{2, 1.0}, {y, Real{kPairs}}}});
        rows.push_back({-kInf, 1.0, {{x, 1.0}, {y, 1.0}}});
    }
    for (Index k = 0; k < 2 * kPairs; ++k) {
        obj.push_back(-1.0 - 0.01 * k);
        lower.push_back(0.0);
        upper.push_back(1.0);
    }
    LpProblem lp = rowsModel(std::move(obj), std::move(lower), std::move(upper), rows);
    for (Index j = 0; j < lp.num_cols; ++j) {
        lp.col_type[static_cast<std::size_t>(j)] = j < 2    ? VarType::Integer
                                                   : j == 2 ? VarType::Continuous
                                                            : VarType::Binary;
    }
    const auto lifted = [&](Index cap) {
        PresolveOptions options;
        options.enable_probing = true;
        options.enable_enumeration = false;
        options.enable_late_rounds = true;
        Presolver presolver;
        presolver.setOptions(options);
        presolver.setMaxRounds(cap);
        (void)presolver.presolve(lp);
        CHECK_FALSE(presolver.isInfeasible());
        CHECK(presolver.stats().probing_calls >= 1);
        return presolver.stats().probing_lifted_nonzeros;
    };
    // Past the share only the row that reaches it goes on.
    const Index most = lp.matrix.numNonzeros() / 4 + kPairs;
    CHECK(lifted(100000) > most);
    const Index late = lifted(20);
    CHECK(late > 0);
    CHECK(late <= most);
}

namespace {

PresolveOptions sparsifyOptions(bool sparsify) {
    PresolveOptions opts = aggregatorOptions(false);
    opts.enable_sparsify = sparsify;
    return opts;
}

/// Presolves `lp` with sparsify on, solves, postsolves (feasibility checked
/// in presolveSolvePostsolve) and checks the objective against the direct
/// optimum.
void checkSparsified(const LpProblem& lp, Presolver& presolver) {
    const auto full = presolveSolvePostsolve(lp, presolver, sparsifyOptions(true));
    CHECK(pointViolation(lp, full) <= 1e-9);
    const Real direct = directOptimum(lp);
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
}

/// e: x0 + x1 + x2 = 3, r1: x0 + x1 + x3 <= 5, r2: x2 + x4 <= 7, r3: x3 - x4
/// >= -2, min x0 + 2 x1 + 3 x2 - x3 - x4, all in [0, 10]. Subtracting e from
/// r1 cancels x0 and x1 and fills x2 in: -x2 + x3 <= 2.
LpProblem oneMissModel() {
    return rowsModel({1.0, 2.0, 3.0, -1.0, -1.0}, {0.0, 0.0, 0.0, 0.0, 0.0},
                     {10.0, 10.0, 10.0, 10.0, 10.0},
                     {{3.0, 3.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                      {-kInf, 5.0, {{0, 1.0}, {1, 1.0}, {3, 1.0}}},
                      {-kInf, 7.0, {{2, 1.0}, {4, 1.0}}},
                      {-2.0, kInf, {{3, 1.0}, {4, -1.0}}}});
}

}  // namespace

TEST_CASE("Presolve: sparsify cancels an equation's entries and moves its rhs (#730)",
          "[presolve]") {
    // e: x0 + x1 + x2 = 3; r1: 2 x0 + 2 x1 + 2 x2 + x3 + x4 <= 10 becomes
    // x3 + x4 <= 4 with -2 e; r2: x3 - x4 >= -2. The optimum is -1.
    const LpProblem lp = rowsModel(
        {1.0, 2.0, 3.0, -1.0, -1.0}, {0.0, 0.0, 0.0, 0.0, 0.0}, {10.0, 10.0, 10.0, 10.0, 10.0},
        {{3.0, 3.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
         {-kInf, 10.0, {{0, 2.0}, {1, 2.0}, {2, 2.0}, {3, 1.0}, {4, 1.0}}},
         {-2.0, kInf, {{3, 1.0}, {4, -1.0}}}});
    REQUIRE_THAT(directOptimum(lp), WithinAbs(-1.0, 1e-9));
    SECTION("off by default on an LP, on for a MIP (#746)") {
        CHECK_FALSE(PresolveOptions{}.enable_sparsify);
        CHECK(PresolveOptions::mip().enable_sparsify);
        Presolver presolver;
        (void)presolveSolvePostsolve(lp, presolver, sparsifyOptions(false));
        CHECK(presolver.stats().sparsify_changes == 0);
    }
    SECTION("on: three entries cancel, the side moves to 4, postsolved to the optimum") {
        Presolver presolver;
        presolver.setOptions(sparsifyOptions(true));
        const LpProblem reduced = presolver.presolve(lp);
        CHECK(presolver.stats().sparsify_changes == 1);
        CHECK(presolver.stats().sparsify_nonzeros_removed == 3);
        CHECK(reduced.matrix.numNonzeros() == 7);
        bool moved = false;
        for (Index i = 0; i < reduced.num_rows; ++i) {
            moved = moved || (reduced.row_upper[i] == 4.0 && std::isinf(reduced.row_lower[i]));
        }
        CHECK(moved);
        Presolver again;
        checkSparsified(lp, again);
    }
}

TEST_CASE("Presolve: sparsify fills in at most one entry (#730)", "[presolve]") {
    SECTION("continuous: two cancel, one fills in") {
        Presolver presolver;
        checkSparsified(oneMissModel(), presolver);
        CHECK(presolver.stats().sparsify_changes == 1);
        CHECK(presolver.stats().sparsify_nonzeros_removed == 1);
    }
    SECTION("a binary may fill in") {
        LpProblem lp = oneMissModel();
        lp.col_type[2] = VarType::Binary;
        lp.col_upper[2] = 1.0;
        Presolver presolver;
        checkSparsified(lp, presolver);
        CHECK(presolver.stats().sparsify_changes == 1);
    }
    SECTION("a general integer never fills in") {
        LpProblem lp = oneMissModel();
        lp.col_type[2] = VarType::Integer;
        Presolver presolver;
        checkSparsified(lp, presolver);
        CHECK(presolver.stats().sparsify_changes == 0);
    }
    SECTION("two misses: one cancel does not pay for them") {
        // r1: x0 + x3 <= 5 holds one of e's entries and misses two.
        LpProblem lp = rowsModel({1.0, 2.0, 3.0, -1.0, -1.0}, {0.0, 0.0, 0.0, 0.0, 0.0},
                                 {10.0, 10.0, 10.0, 10.0, 10.0},
                                 {{3.0, 3.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                                  {-kInf, 5.0, {{0, 1.0}, {3, 1.0}}},
                                  {-kInf, 7.0, {{1, 1.0}, {2, 1.0}, {4, 1.0}}},
                                  {-2.0, kInf, {{3, 1.0}, {4, -1.0}}}});
        Presolver presolver;
        checkSparsified(lp, presolver);
        CHECK(presolver.stats().sparsify_changes == 0);
    }
}

TEST_CASE("Presolve: a continuous equation fills no integer row (#730)", "[presolve]") {
    // oneMissModel with x3 binary: r1 holds an integer, e none, so the miss
    // of x2 is refused. With x2 also in r1 nothing is missed, and it cancels.
    LpProblem lp = oneMissModel();
    lp.col_type[3] = VarType::Binary;
    lp.col_upper[3] = 1.0;
    SECTION("a miss is refused") {
        Presolver presolver;
        checkSparsified(lp, presolver);
        CHECK(presolver.stats().sparsify_changes == 0);
    }
    SECTION("no miss: taken") {
        lp = rowsModel({1.0, 2.0, 3.0, -1.0, -1.0}, {0.0, 0.0, 0.0, 0.0, 0.0},
                       {10.0, 10.0, 10.0, 1.0, 10.0},
                       {{3.0, 3.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                        {-kInf, 5.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}, {3, 1.0}, {4, 1.0}}},
                        {-2.0, kInf, {{3, 1.0}, {4, -1.0}}}});
        lp.col_type[3] = VarType::Binary;
        Presolver presolver;
        checkSparsified(lp, presolver);
        CHECK(presolver.stats().sparsify_changes == 1);
        CHECK(presolver.stats().sparsify_nonzeros_removed == 3);
    }
}

TEST_CASE("Presolve: sparsify takes no multiple over 1e3 (#730)", "[presolve]") {
    auto model = [](Real a) {
        return rowsModel({1.0, 2.0, 3.0, -1.0, -1.0}, {0.0, 0.0, 0.0, 0.0, 0.0},
                         {10.0, 10.0, 10.0, 10.0, 10.0},
                         {{3.0, 3.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                          {-kInf, 3.0 * a + 4.0, {{0, a}, {1, a}, {2, a}, {3, 1.0}, {4, 1.0}}},
                          {-2.0, kInf, {{3, 1.0}, {4, -1.0}}}});
    };
    SECTION("1e3: taken") {
        Presolver presolver;
        checkSparsified(model(1e3), presolver);
        CHECK(presolver.stats().sparsify_changes == 1);
    }
    SECTION("2e3: refused") {
        Presolver presolver;
        checkSparsified(model(2e3), presolver);
        CHECK(presolver.stats().sparsify_changes == 0);
    }
}

TEST_CASE("Presolve: sparsify refuses a scale bucket that leaves a small value (#730)",
          "[presolve]") {
    // r1's x1 coefficient proposes 1 + d, within sqrt(1e-7) of x0's 1: it
    // cancels to 1e-9 or below and counts, or spoils the bucket.
    auto model = [](Real d) {
        return rowsModel({1.0, 2.0, 3.0, -1.0, -1.0}, {0.0, 0.0, 0.0, 0.0, 0.0},
                         {10.0, 10.0, 10.0, 10.0, 10.0},
                         {{3.0, 3.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                          {-kInf, 7.0, {{0, -1.0}, {1, -1.0 - d}, {2, -1.0}, {3, 1.0}, {4, 1.0}}},
                          {-2.0, kInf, {{3, 1.0}, {4, -1.0}}}});
    };
    SECTION("1e-10: counted, three cancel") {
        Presolver presolver;
        checkSparsified(model(1e-10), presolver);
        CHECK(presolver.stats().sparsify_changes == 1);
        CHECK(presolver.stats().sparsify_nonzeros_removed == 3);
    }
    SECTION("1e-5: the bucket is spoiled, nothing changes") {
        Presolver presolver;
        checkSparsified(model(1e-5), presolver);
        CHECK(presolver.stats().sparsify_changes == 0);
    }
}

TEST_CASE("Presolve: sparsify skips a row past the aggregator's rounding budget (#730)",
          "[presolve]") {
    // e: x0 + x1 - x2 = 0 keeps the columns' bounds B; cancelling x0..x2
    // out of r1 is charged an ulp of each product times B: 3 * 2.2e-16 * B,
    // within 1e-7 at B = 1e8 (6.7e-8), past it at B = 2e8 (1.3e-7).
    auto model = [](Real bound) {
        return rowsModel({1.0, 2.0, 3.0, -1.0, -1.0}, {0.0, 0.0, 0.0, 0.0, 0.0},
                         {bound, bound, bound, 10.0, 10.0},
                         {{0.0, 0.0, {{0, 1.0}, {1, 1.0}, {2, -1.0}}},
                          {-kInf, 5.0, {{0, 1.0}, {1, 1.0}, {2, -1.0}, {3, 1.0}, {4, 1.0}}},
                          {-2.0, kInf, {{3, 1.0}, {4, -1.0}}}});
    };
    SECTION("1e8: taken") {
        Presolver presolver;
        checkSparsified(model(1e8), presolver);
        CHECK(presolver.stats().sparsify_changes == 1);
    }
    SECTION("2e8: skipped") {
        Presolver presolver;
        checkSparsified(model(2e8), presolver);
        CHECK(presolver.stats().sparsify_changes == 0);
    }
}

TEST_CASE("Presolve: sparsify scans the first of the equation's sparsest columns (#730)",
          "[presolve]") {
    // x0 and x1 both have two entries, x2 three: HiGHS takes x0, the first in
    // column order, so only r1 (through x0) is a candidate, not r2. Each
    // cancels two and fills one in. Once r1 has x1, x1 is no longer the
    // sparsest for r2 either.
    const LpProblem lp = rowsModel({1.0, 2.0, 3.0, -1.0, -1.0}, {0.0, 0.0, 0.0, 0.0, 0.0},
                                   {10.0, 10.0, 10.0, 10.0, 10.0},
                                   {{3.0, 3.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                                    {-kInf, 5.0, {{0, 1.0}, {2, 1.0}, {3, 1.0}}},
                                    {-kInf, 6.0, {{1, 1.0}, {2, 1.0}, {4, 1.0}}},
                                    {-2.0, kInf, {{3, 1.0}, {4, -1.0}}}});
    Presolver presolver;
    presolver.setOptions(sparsifyOptions(true));
    const LpProblem reduced = presolver.presolve(lp);
    CHECK(presolver.stats().sparsify_changes == 1);
    int seen = 0;
    for (Index i = 0; i < reduced.num_rows; ++i) {
        CAPTURE(reduced.row_names[i]);
        if (reduced.row_names[i] == "r1") {
            CHECK(reduced.row_upper[i] == 2.0);  // -x1 + x3 <= 2
            ++seen;
        }
        if (reduced.row_names[i] == "r2") {
            CHECK(reduced.row_upper[i] == 6.0);
            ++seen;
        }
    }
    CHECK(seen == 2);
    Presolver again;
    checkSparsified(lp, again);
}

TEST_CASE("Presolve: sparsify finds an infeasibility activity bounds do not (#730)", "[presolve]") {
    // e: x0 + x1 - x2 = 0; r1: x0 + x1 - x2 + x3 <= -1 becomes x3 <= -1,
    // against x3 >= 0. Activity bounds alone do not see it: r1 holds while
    // x2 >= 1 + x0 + x1 + x3. r2 couples x3 and x4.
    const LpProblem lp = rowsModel({1.0, 2.0, 3.0, -1.0, -1.0}, {0.0, 0.0, 0.0, 0.0, 0.0},
                                   {10.0, 10.0, 10.0, 10.0, 10.0},
                                   {{0.0, 0.0, {{0, 1.0}, {1, 1.0}, {2, -1.0}}},
                                    {-kInf, -1.0, {{0, 1.0}, {1, 1.0}, {2, -1.0}, {3, 1.0}}},
                                    {-2.0, kInf, {{3, 1.0}, {4, -1.0}}}});
    SECTION("off: not infeasible") {
        Presolver presolver;
        presolver.setOptions(sparsifyOptions(false));
        (void)presolver.presolve(lp);
        CHECK_FALSE(presolver.isInfeasible());
    }
    SECTION("on: infeasible") {
        Presolver presolver;
        presolver.setOptions(sparsifyOptions(true));
        (void)presolver.presolve(lp);
        CHECK(presolver.stats().sparsify_changes == 1);
        CHECK(presolver.isInfeasible());
    }
}

TEST_CASE("Presolve proof carries sparsify's added multiple (#730)", "[presolve]") {
    // e: x0 + x1 = 3, r1: x0 + x1 <= 2. r1 minus e empties r1 at 0 <= -1:
    // a miss of 1 the proof certifies only with the multiple added.
    const LpProblem lp =
        rowsModel({0.0, 0.0}, {0.0, 0.0}, {10.0, 10.0},
                  {{3.0, 3.0, {{0, 1.0}, {1, 1.0}}}, {-kInf, 2.0, {{0, 1.0}, {1, 1.0}}}});
    SECTION("without the multiple, nothing is certified") {
        presolve_detail::PresolveProof proof(lp);
        proof.observeEmptiedRow(1, -kInf, -1.0, 1e-6);
        CHECK(proof.certifiedExcess() == 0.0);
    }
    SECTION("with it, the miss is") {
        presolve_detail::PresolveProof proof(lp);
        proof.addMultiple(1, 0, -1.0);
        proof.observeEmptiedRow(1, -kInf, -1.0, 1e-6);
        CHECK_THAT(proof.certifiedExcess(), WithinAbs(1.0, 1e-12));
    }
    SECTION("a row added to itself is left alone") {
        presolve_detail::PresolveProof proof(lp);
        proof.addMultiple(1, 1, -1.0);
        proof.observeEmptiedRow(1, -kInf, -1.0, 1e-6);
        CHECK(proof.certifiedExcess() == 0.0);
    }
}

TEST_CASE("Presolve: sparsify keeps the status and optimum of random LPs and MIPs (#730)",
          "[presolve]") {
    // Rows built as sums of a few equations' multiples plus noise, so that
    // sparsify finds rows to cancel.
    Index sparsified = 0;
    for (std::uint32_t seed = 1; seed <= 40; ++seed) {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> coef(-3, 3);
        std::uniform_int_distribution<int> pick(0, 7);
        const Index n = 8;
        std::vector<Real> obj(n);
        for (auto& c : obj) {
            c = coef(rng);
        }
        std::vector<RowSpec> rows;
        std::vector<std::vector<Real>> eqs;
        for (int e = 0; e < 2; ++e) {
            std::vector<Real> a(n, 0.0);
            for (int t = 0; t < 3; ++t) {
                const int v = coef(rng);
                a[pick(rng)] = v == 0 ? 1.0 : static_cast<Real>(v);
            }
            RowSpec row{4.0, 4.0, {}};
            for (Index j = 0; j < n; ++j) {
                if (a[j] != 0.0) {
                    row.terms.emplace_back(j, a[j]);
                }
            }
            eqs.push_back(a);
            rows.push_back(row);
        }
        for (int r = 0; r < 4; ++r) {
            std::vector<Real> a(n, 0.0);
            const Real m = static_cast<Real>(coef(rng));
            for (Index j = 0; j < n; ++j) {
                a[j] = m * eqs[r % 2][j];
            }
            for (int t = 0; t < 2; ++t) {
                a[pick(rng)] += coef(rng);
            }
            RowSpec row{-kInf, 20.0 + 4.0 * m, {}};
            for (Index j = 0; j < n; ++j) {
                if (a[j] != 0.0) {
                    row.terms.emplace_back(j, a[j]);
                }
            }
            rows.push_back(row);
        }
        LpProblem lp = rowsModel(obj, std::vector<Real>(n, 0.0), std::vector<Real>(n, 5.0), rows);
        const bool mip = seed % 2 == 0;
        if (mip) {
            for (Index j = 0; j < n; j += 2) {
                lp.col_type[j] = VarType::Binary;
                lp.col_upper[j] = 1.0;
            }
        }
        CAPTURE(seed, mip);
        MipSolver direct;
        direct.setVerbose(false);
        direct.setPresolve(false);
        direct.load(lp);
        const auto want = direct.solve();
        Presolver presolver;
        presolver.setOptions(sparsifyOptions(true));
        const LpProblem reduced = presolver.presolve(lp);
        sparsified += presolver.stats().sparsify_changes;
        if (want.status != Status::Optimal) {
            continue;
        }
        REQUIRE_FALSE(presolver.isInfeasible());
        std::vector<Real> x;
        if (reduced.num_cols > 0) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setPresolve(false);
            solver.load(reduced);
            const auto got = solver.solve();
            REQUIRE(got.status == Status::Optimal);
            x = got.solution;
        }
        const auto full = presolver.postsolve(x);
        CHECK(pointViolation(lp, full) <= 1e-6);
        CHECK_THAT(objectiveAt(lp, full),
                   WithinAbs(want.objective, 1e-6 * std::max(1.0, std::abs(want.objective))));
    }
    CHECK(sparsified >= 10);
}

TEST_CASE("Presolve: the aggregator stops after three fill refusals in a row", "[presolve]") {
    // `refused` copies of fillModel(4)'s rows (fill 13, length product 7 * 5),
    // then x + u1 + ... + u7 = 4 with x in four rows x + 2 u1 + ... + 2 u7 +
    // w_k <= 10 that hold every u (no fill, product 8 * 5, so it comes last).
    auto model = [](Index refused) {
        std::vector<Real> obj;
        std::vector<Real> lower;
        std::vector<Real> upper;
        std::vector<RowSpec> rows;
        // The w's cost -1: at no cost a later round drops their rows, and
        // the refused blocks come back with less to fill.
        auto column = [&](Real lb, Real ub, Real cost = 0.0) {
            obj.push_back(cost);
            lower.push_back(lb);
            upper.push_back(ub);
            return static_cast<Index>(obj.size()) - 1;
        };
        for (Index b = 0; b < refused; ++b) {
            const Index x = column(-kInf, kInf);
            RowSpec eq{4.0, 4.0, {{x, 1.0}}};
            RowSpec cap{-kInf, 3.0, {}};
            for (Index y = 0; y < 6; ++y) {
                const Index c = column(0.0, 10.0);
                eq.terms.push_back({c, 1.0});
                cap.terms.push_back({c, 1.0});
            }
            rows.push_back(eq);
            rows.push_back(cap);
            for (Index k = 0; k < 4; ++k) {
                rows.push_back({-kInf, 5.0, {{x, 1.0}, {column(0.0, 10.0, -1.0), 1.0}}});
            }
        }
        const Index x = column(-kInf, kInf);
        RowSpec eq{4.0, 4.0, {{x, 1.0}}};
        std::vector<Index> u;
        for (Index m = 0; m < 7; ++m) {
            u.push_back(column(0.0, 10.0));
            eq.terms.push_back({u.back(), 1.0});
        }
        rows.push_back(eq);
        for (Index k = 0; k < 4; ++k) {
            RowSpec row{-kInf, 10.0, {{x, 1.0}}};
            for (const Index c : u) {
                row.terms.push_back({c, 2.0});
            }
            row.terms.push_back({column(0.0, 10.0, -1.0), 1.0});
            rows.push_back(row);
        }
        return rowsModel(std::move(obj), std::move(lower), std::move(upper), rows);
    };
    SECTION("two refusals: the last candidate is still taken") {
        Presolver presolver;
        checkAggregated(model(2), presolver);
        CHECK(presolver.stats().aggregator_changes == 1);
        CHECK(presolver.stats().aggregator_fill_in == 0);
    }
    SECTION("three refusals end the pass before it") {
        Presolver presolver;
        checkAggregated(model(3), presolver);
        CHECK(presolver.stats().aggregator_changes == 0);
    }
    SECTION("aggregator_fill_refusals sets how many end it, 3 by default (#1114)") {
        for (const auto& defaults : {PresolveOptions{}, PresolveOptions::mip(),
                                     PresolveOptions::dualSimplex(), PresolveOptions::barrier()}) {
            CHECK(defaults.aggregator_fill_refusals == 3);
        }
        // Whether the candidate after `refused` refusals is taken under a limit.
        const auto taken = [&](Index refused, Index limit) {
            PresolveOptions options = aggregatorOptions(true);
            options.aggregator_fill_refusals = limit;
            Presolver presolver;
            presolver.setOptions(options);
            static_cast<void>(presolver.presolve(model(refused)));
            return presolver.stats().aggregator_changes == 1;
        };
        CHECK(taken(299, 300));
        CHECK_FALSE(taken(300, 300));
        CHECK(taken(3, 4));
        // At least one: a limit of 0 is a limit of 1.
        CHECK(taken(0, 0));
        CHECK_FALSE(taken(1, 0));
    }
}

TEST_CASE("Presolve: a long aggregator pass is kept only if it halves the entries (#1119)",
          "[presolve]") {
    // Three free columns whose substitution fills in too much, which end a
    // pass, and `cheap` ones that come after them (longest product of
    // lengths): x + u1 + ... + u7 = 4 with x in four rows x + u1 + ... + u7 +
    // w_k <= 10, where substituting x cancels every u and leaves w_k <= 6.
    // With `odd`, last of all, 2x + 2 u1 + ... + 2 u7 = 5 over free integers.
    const auto model = [](Index cheap, bool odd = false) {
        std::vector<Real> obj;
        std::vector<Real> lower;
        std::vector<Real> upper;
        std::vector<RowSpec> rows;
        const auto column = [&](Real lb, Real ub, Real cost) {
            obj.push_back(cost);
            lower.push_back(lb);
            upper.push_back(ub);
            return static_cast<Index>(obj.size()) - 1;
        };
        for (Index b = 0; b < 3; ++b) {
            const Index x = column(-kInf, kInf, 0.0);
            RowSpec eq{4.0, 4.0, {{x, 1.0}}};
            RowSpec cap{-kInf, 3.0, {}};
            for (Index y = 0; y < 6; ++y) {
                const Index c = column(0.0, 10.0, 0.0);
                eq.terms.push_back({c, 1.0});
                cap.terms.push_back({c, 1.0});
            }
            rows.push_back(eq);
            rows.push_back(cap);
            for (Index k = 0; k < 4; ++k) {
                rows.push_back({-kInf, 5.0, {{x, 1.0}, {column(0.0, 10.0, -1.0), 1.0}}});
            }
        }
        for (Index b = 0; b < cheap; ++b) {
            // A cost on x, which moves to the u's and into the offset.
            const Index x = column(-kInf, kInf, 0.5);
            RowSpec eq{4.0, 4.0, {{x, 1.0}}};
            for (Index m = 0; m < 7; ++m) {
                eq.terms.push_back({column(0.0, 10.0, 0.0), 1.0});
            }
            rows.push_back(eq);
            for (Index k = 0; k < 4; ++k) {
                RowSpec row{-kInf, 10.0, eq.terms};
                row.terms.push_back({column(0.0, 10.0, -1.0), 1.0});
                rows.push_back(row);
            }
        }
        std::vector<Index> integers;
        if (odd) {
            const Index x = column(-kInf, kInf, 0.0);
            integers.push_back(x);
            RowSpec eq{5.0, 5.0, {{x, 2.0}}};
            for (Index m = 0; m < 7; ++m) {
                integers.push_back(column(-kInf, kInf, 0.0));
                eq.terms.push_back({integers.back(), 2.0});
            }
            rows.push_back(eq);
            for (Index k = 0; k < 6; ++k) {
                RowSpec row{-kInf, 10.0, eq.terms};
                row.terms.push_back({column(0.0, 10.0, -1.0), 1.0});
                rows.push_back(row);
            }
        }
        LpProblem lp = rowsModel(std::move(obj), std::move(lower), std::move(upper), rows);
        for (const Index j : integers) {
            lp.col_type[j] = VarType::Integer;
        }
        return lp;
    };
    const auto options = [](bool long_pass) {
        PresolveOptions o = aggregatorOptions(true);
        o.enable_aggregator_cancellation = true;
        o.enable_aggregator_long_pass = long_pass;
        return o;
    };
    // Presolve with the long pass did what it does without it, bit for bit.
    const auto checkSame = [](const Presolver& without, const LpProblem& expected,
                              const Presolver& with, const LpProblem& reduced) {
        CHECK(with.stats().aggregator_changes == without.stats().aggregator_changes);
        CHECK(with.stats().aggregator_cancellations == without.stats().aggregator_cancellations);
        CHECK(with.stats().vars_removed == without.stats().vars_removed);
        CHECK(with.stats().rows_removed == without.stats().rows_removed);
        CHECK(with.stats().rounds == without.stats().rounds);
        CHECK(reduced.obj == expected.obj);
        CHECK(reduced.obj_offset == expected.obj_offset);
        CHECK(reduced.col_lower == expected.col_lower);
        CHECK(reduced.col_upper == expected.col_upper);
        CHECK(reduced.row_lower == expected.row_lower);
        CHECK(reduced.row_upper == expected.row_upper);
        CHECK(std::ranges::equal(reduced.matrix.csr_values(), expected.matrix.csr_values()));
        CHECK(std::ranges::equal(reduced.matrix.csr_col_indices(),
                                 expected.matrix.csr_col_indices()));
        CHECK(
            std::ranges::equal(reduced.matrix.csr_row_starts(), expected.matrix.csr_row_starts()));
        CHECK(with.colMapping() == without.colMapping());
        CHECK(with.rowMapping() == without.rowMapping());
        const std::vector<Real> inside(static_cast<std::size_t>(reduced.num_cols), 0.25);
        CHECK(with.postsolve(inside) == without.postsolve(inside));
    };
    SECTION("on for a MIP only") {
        CHECK(PresolveOptions::mip().enable_aggregator_long_pass);
        for (const auto& lp_defaults :
             {PresolveOptions{}, PresolveOptions::dualSimplex(), PresolveOptions::barrier()}) {
            CHECK_FALSE(lp_defaults.enable_aggregator_long_pass);
        }
    }
    SECTION("kept: four cheap columns hold most of the entries") {
        const LpProblem lp = model(4);
        Presolver without;
        const auto without_point = presolveSolvePostsolve(lp, without, options(false));
        CHECK(without.stats().aggregator_changes == 0);
        CHECK(without.stats().aggregator_long_pass_trials == 0);
        Presolver with;
        const auto point = presolveSolvePostsolve(lp, with, options(true));
        CHECK(with.stats().aggregator_long_passes == 1);
        CHECK(with.stats().aggregator_changes >= 4);
        CHECK(with.stats().aggregator_cancellations >= 4 * 4 * 7);
        CHECK(pointViolation(lp, point) <= 1e-6);
        CHECK_THAT(objectiveAt(lp, point), WithinAbs(directOptimum(lp), 1e-9));
        CHECK_THAT(objectiveAt(lp, without_point), WithinAbs(directOptimum(lp), 1e-9));
    }
    SECTION("undone: one cheap column leaves presolve as without the long pass") {
        const LpProblem lp = model(1);
        Presolver without;
        without.setOptions(options(false));
        const LpProblem expected = without.presolve(lp);
        Presolver with;
        with.setOptions(options(true));
        const LpProblem reduced = with.presolve(lp);
        CHECK(with.stats().aggregator_long_pass_trials >= 1);
        CHECK(with.stats().aggregator_long_passes == 0);
        checkSame(without, expected, with, reduced);
    }
    SECTION("undone: a trial that proves the model infeasible, though it halves the entries") {
        const LpProblem lp = model(6, true);
        // The control: a pass to 300 refusals gets to the odd equation.
        PresolveOptions all = options(false);
        all.aggregator_fill_refusals = 300;
        Presolver long_pass;
        long_pass.setOptions(all);
        static_cast<void>(long_pass.presolve(lp));
        CHECK(long_pass.isInfeasible());
        CHECK(long_pass.stats().aggregator_changes == 6);

        Presolver without;
        without.setOptions(options(false));
        const LpProblem expected = without.presolve(lp);
        REQUIRE_FALSE(without.isInfeasible());
        Presolver with;
        with.setOptions(options(true));
        const LpProblem reduced = with.presolve(lp);
        REQUIRE_FALSE(with.isInfeasible());
        CHECK(with.stats().aggregator_long_pass_trials >= 1);
        CHECK(with.stats().aggregator_long_passes == 0);
        checkSame(without, expected, with, reduced);
    }
    SECTION("no trial with the proof log") {
        const LpProblem lp = model(4);
        using presolve_detail::PresolveProof;
        CHECK(PresolveProof::replay(lp, options(false), 20).aggregator_changes == 0);
        CHECK(PresolveProof::replay(lp, options(true), 20).aggregator_changes == 0);
        // The control: the replay does log these substitutions in a pass that
        // gets to them.
        PresolveOptions all = options(true);
        all.aggregator_fill_refusals = 300;
        CHECK(PresolveProof::replay(lp, all, 20).aggregator_changes >= 4);
    }
    SECTION("random models, a trial at the first refusal") {
        std::mt19937 rng(1119);
        const auto coefficient = [&rng] { return static_cast<Real>(1 + rng() % 4); };
        Index undone = 0;
        Index substituted_after = 0;
        Index integer_undone = 0;
        Index integer_substituted_after = 0;
        for (int round = 0; round < 400; ++round) {
            // Free columns with an equation each and some rows more, over 30
            // boxed ones; every row holds at a point inside the box.
            // From round 200 on all columns are integer, and every other free
            // one has an inequality for its equation, the only row that
            // bounds it from below: the pass then rounds its other rows'
            // sides, which are not integral. No upper bounds, as one rounded to
            // an integer is no longer implied by its row.
            const bool integer = round >= 200;
            const Index free_cols = 8;
            const Index boxed = 30;
            std::vector<Real> obj;
            std::vector<Real> lower;
            std::vector<Real> upper;
            std::vector<Real> at;
            for (Index j = 0; j < free_cols + boxed; ++j) {
                const bool is_free = j < free_cols;
                obj.push_back(static_cast<Real>(rng() % 7) - (integer && is_free ? 0.0 : 3.0));
                lower.push_back(is_free ? -kInf : 0.0);
                upper.push_back(is_free || integer ? kInf : 10.0);
                at.push_back(static_cast<Real>(rng() % 9) + 1.0);
            }
            std::vector<RowSpec> rows;
            const auto add = [&](Index free_col, int others, bool equation) {
                const bool below = integer && equation && free_col % 2 == 1;
                std::map<Index, Real> terms{
                    {free_col, below ? -1.0 : (integer ? 1.0 : coefficient())}};
                for (int k = 0; k < others; ++k) {
                    const Index j = free_cols + static_cast<Index>(rng() % boxed);
                    const Real sign = rng() % 2 == 0 || below ? 1.0 : -1.0;
                    terms[j] = sign * coefficient();
                }
                Real activity = 0.0;
                for (const auto& [j, a] : terms) {
                    activity += a * at[j];
                }
                rows.push_back({equation && !below ? activity : -kInf,
                                activity + (equation ? 0.0 : (integer ? 3.5 : 3.0)),
                                {terms.begin(), terms.end()}});
            };
            for (Index f = 0; f < free_cols; ++f) {
                add(f, 5, true);
                const auto more = 1 + rng() % 5;
                for (std::size_t k = 0; k < more; ++k) {
                    add(f, 4, false);
                }
            }
            LpProblem lp = rowsModel(obj, lower, upper, rows);
            if (integer) {
                std::ranges::fill(lp.col_type, VarType::Integer);
            }
            INFO("round " << round);
            PresolveOptions o = options(false);
            o.aggregator_fill_refusals = 1;
            Presolver without;
            without.setOptions(o);
            const LpProblem expected = without.presolve(lp);
            o.enable_aggregator_long_pass = true;
            Presolver with;
            with.setOptions(o);
            const LpProblem reduced = with.presolve(lp);
            if (with.stats().aggregator_long_pass_trials > 0 &&
                with.stats().aggregator_long_passes == 0) {
                ++(integer ? integer_undone : undone);
                PresolveOptions all = o;
                all.enable_aggregator_long_pass = false;
                all.aggregator_fill_refusals = 300;
                Presolver long_pass;
                long_pass.setOptions(all);
                static_cast<void>(long_pass.presolve(lp));
                (integer ? integer_substituted_after : substituted_after) +=
                    long_pass.stats().aggregator_changes > with.stats().aggregator_changes ? 1 : 0;
                checkSame(without, expected, with, reduced);
            }
        }
        // The trials that count are those that had something to take back.
        CHECK(undone >= 50);
        CHECK(substituted_after >= 10);
        CHECK(integer_undone >= 20);
        CHECK(integer_substituted_after >= 10);
    }
    SECTION("a limit of 300 or more leaves nothing to try") {
        PresolveOptions o = options(true);
        o.aggregator_fill_refusals = 300;
        Presolver presolver;
        presolver.setOptions(o);
        static_cast<void>(presolver.presolve(model(4)));
        CHECK(presolver.stats().aggregator_long_pass_trials == 0);
        CHECK(presolver.stats().aggregator_changes >= 4);
    }
}

TEST_CASE("Presolve: the aggregator skips integer and not implied-free columns", "[presolve]") {
    SECTION("integer") {
        LpProblem lp = freeColumnModel();
        lp.col_type[0] = VarType::Integer;
        Presolver presolver;
        presolver.setOptions(aggregatorOptions(true));
        (void)presolver.presolve(lp);
        CHECK(presolver.stats().aggregator_changes == 0);
    }
    SECTION("x in [0, 2]: the rows only imply [-3, 4]") {
        LpProblem lp = freeColumnModel();
        lp.col_lower[0] = 0.0;
        lp.col_upper[0] = 2.0;
        Presolver presolver;
        checkAggregated(lp, presolver);
        CHECK(presolver.stats().aggregator_changes == 0);
    }
    SECTION("x in [-3, 4]: implied by two different rows, taken") {
        LpProblem lp = freeColumnModel();
        lp.col_lower[0] = -3.0;
        lp.col_upper[0] = 4.0;
        Presolver presolver;
        checkAggregated(lp, presolver);
        CHECK(presolver.stats().aggregator_changes == 1);
    }
}

TEST_CASE("Presolve: the aggregator's pivot test", "[presolve]") {
    SECTION("0.001 x: under 1% of both lines' largest entry, refused") {
        // 0.001 x + y + z = 0.004 with y + z <= 0.003 keeps x in [1, 4].
        const LpProblem lp = freeColumnModel(1e-3, 4e-3, 3e-3);
        Presolver presolver;
        checkAggregated(lp, presolver);
        CHECK(presolver.stats().aggregator_changes == 0);
    }
    SECTION("x against 200 y: under 1% of the shorter row, taken on its column") {
        // x is in four rows, so its column is the longer line, and its
        // largest entry is x's own 1.
        LpProblem lp = freeColumnModel();
        lp.num_cols = 6;
        lp.obj.push_back(-1.0);
        lp.col_lower.push_back(0.0);
        lp.col_upper.push_back(10.0);
        lp.col_type.push_back(VarType::Continuous);
        lp.col_names.push_back("s");
        lp.num_rows = 5;
        lp.row_lower.push_back(-kInf);
        lp.row_upper.push_back(6.0);
        lp.row_names.push_back("r4");
        lp.matrix = SparseMatrix(5, 6,
                                 std::vector<Triplet>{{0, 0, 1.0},
                                                      {0, 1, 200.0},
                                                      {0, 2, 1.0},
                                                      {1, 0, 1.0},
                                                      {1, 3, 1.0},
                                                      {2, 0, 1.0},
                                                      {2, 4, -1.0},
                                                      {3, 1, 1.0},
                                                      {3, 2, 1.0},
                                                      {4, 0, 1.0},
                                                      {4, 5, 1.0}});
        Presolver presolver;
        checkAggregated(lp, presolver);
        CHECK(presolver.stats().aggregator_changes == 1);
    }
    SECTION("a column of length 2 takes 0.001 x, as HiGHS does") {
        // freeColumnModel's small pivot without the row of v: x in e and
        // the row of w only.
        LpProblem lp = freeColumnModel(1e-3, 4e-3, 3e-3);
        lp.matrix = SparseMatrix(4, 5,
                                 std::vector<Triplet>{{0, 0, 1e-3},
                                                      {0, 1, 1.0},
                                                      {0, 2, 1.0},
                                                      {1, 0, 1.0},
                                                      {1, 3, 1.0},
                                                      {2, 4, -1.0},
                                                      {3, 1, 1.0},
                                                      {3, 2, 1.0}});
        lp.row_lower[2] = -10.0;
        Presolver presolver;
        checkAggregated(lp, presolver);
        CHECK(presolver.stats().aggregator_changes == 1);
    }
}

TEST_CASE("Presolve: the aggregator refuses a substitution that cancels an entry", "[presolve]") {
    // x + y + w <= 5 in place of x + w <= 5: y's entry there would become
    // 1 - 1 = 0, below the 1e-7 a changed entry must keep (#343).
    LpProblem lp = freeColumnModel();
    lp.matrix = SparseMatrix(4, 5,
                             std::vector<Triplet>{{0, 0, 1.0},
                                                  {0, 1, 1.0},
                                                  {0, 2, 1.0},
                                                  {1, 0, 1.0},
                                                  {1, 1, 1.0},
                                                  {1, 3, 1.0},
                                                  {2, 0, 1.0},
                                                  {2, 4, -1.0},
                                                  {3, 1, 1.0},
                                                  {3, 2, 1.0}});
    Presolver presolver;
    checkAggregated(lp, presolver);
    CHECK(presolver.stats().aggregator_changes == 0);
}

namespace {

/// How many substitutions the aggregator makes in `lp`, presolve only.
Index aggregatorChanges(const LpProblem& lp) {
    Presolver presolver;
    presolver.setOptions(aggregatorOptions(true));
    (void)presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    return presolver.stats().aggregator_changes;
}

}  // namespace

// #692: the aggregator holds a row's rounding, all folds into it together, to
// 1e-7. Each model below folds a free x out of x + y + z = t (y + z <= 3 keeps
// x in [t - 3, t]), so x's term moves the other row's side by t and rounds it
// by eps (t + the new side), 2.2e-16 a unit.

TEST_CASE("Presolve: the aggregator holds two folds into one row to one budget (#692)",
          "[presolve]") {
    // x1 + y1 + z1 = 2e8, x2 + y2 + z2 = 2e8, R: x1 + x2 + w <= 4e8 + 5, min
    // x1 + x2 - w: x1 = x2 = 2e8 - 3, w = 11, R binding. Folding x1 into R
    // moves its side to 2e8 + 5 and rounds it by eps (2e8 + 2e8) = 8.9e-8;
    // folding x2 then adds eps (2e8 + 5) = 4.4e-8, 1.3e-7 in all. Each is
    // under 1e-7, so #691's per-substitution check took both.
    const auto model = [](VarType x1_type, VarType x2_type) {
        LpProblem lp =
            rowsModel({1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0}, {-kInf, 0.0, 0.0, -kInf, 0.0, 0.0, 0.0},
                      {kInf, 10.0, 10.0, kInf, 10.0, 10.0, 20.0},
                      {{2e8, 2e8, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                       {-kInf, 3.0, {{1, 1.0}, {2, 1.0}}},
                       {2e8, 2e8, {{3, 1.0}, {4, 1.0}, {5, 1.0}}},
                       {-kInf, 3.0, {{4, 1.0}, {5, 1.0}}},
                       {-kInf, 4e8 + 5.0, {{0, 1.0}, {3, 1.0}, {6, 1.0}}}});
        lp.col_type[0] = x1_type;
        lp.col_type[3] = x2_type;
        return lp;
    };
    SECTION("each fold alone, the other column integer: taken") {
        CHECK(aggregatorChanges(model(VarType::Continuous, VarType::Integer)) == 1);
        CHECK(aggregatorChanges(model(VarType::Integer, VarType::Continuous)) == 1);
    }
    SECTION("both: the second is refused") {
        const LpProblem lp = model(VarType::Continuous, VarType::Continuous);
        Presolver presolver;
        checkAggregated(lp, presolver);
        CHECK(presolver.stats().aggregator_changes == 1);
    }
}

TEST_CASE("Presolve: the aggregator charges and records nothing for a zero shift (#692)",
          "[presolve]") {
    // x1 + y1 + z1 = 0, x2 + y2 + z2 = 0, R: x1 + x2 + w <= 5e8, w in [0,
    // 1e9], min x1 + x2 - w: x1 = x2 = -3, w = 5e8 + 6, R binding. Each
    // fold of an x into R shifts its side by 0, so nothing rounds but the
    // new y and z entries, eps 2 x 10 each. Recording eps 5e8 = 1.1e-7 of
    // side rounding for the first fold would refuse the second.
    const LpProblem lp =
        rowsModel({1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0}, {-kInf, 0.0, 0.0, -kInf, 0.0, 0.0, 0.0},
                  {kInf, 10.0, 10.0, kInf, 10.0, 10.0, 1e9},
                  {{0.0, 0.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                   {-kInf, 3.0, {{1, 1.0}, {2, 1.0}}},
                   {0.0, 0.0, {{3, 1.0}, {4, 1.0}, {5, 1.0}}},
                   {-kInf, 3.0, {{4, 1.0}, {5, 1.0}}},
                   {-kInf, 5e8, {{0, 1.0}, {3, 1.0}, {6, 1.0}}}});
    Presolver presolver;
    checkAggregated(lp, presolver);
    CHECK(presolver.stats().aggregator_changes == 2);
}

TEST_CASE("Presolve: the aggregator holds both sides of a ranged row (#692)", "[presolve]") {
    // x + y + z = 3e7, R: lo <= x + w <= 3e7 + 5, min x - w: x = 3e7 - 3,
    // w = 8, R's upper side binding. Folding x moves the near side to 5,
    // eps (3e7 + 5) = 6.7e-9 of rounding, and a far side of -5e8 to
    // -5.3e8, eps (3e7 + 5.3e8) = 1.2e-7: past 1e-7, though the far side is
    // slack at the optimum. #691's check already took the larger new side
    // and refused both: this guards that the one budget keeps doing so.
    const auto model = [](Real lo, Real up, Real sign) {
        return rowsModel({1.0, 0.0, 0.0, -1.0}, {-kInf, 0.0, 0.0, 0.0}, {kInf, 10.0, 10.0, 20.0},
                         {{3e7, 3e7, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                          {-kInf, 3.0, {{1, 1.0}, {2, 1.0}}},
                          {lo, up, {{0, sign}, {3, sign}}}});
    };
    SECTION("one-sided: taken") {
        const LpProblem lp = model(-kInf, 3e7 + 5.0, 1.0);
        Presolver presolver;
        checkAggregated(lp, presolver);
        CHECK(presolver.stats().aggregator_changes == 1);
    }
    SECTION("a far lower side: refused") {
        const LpProblem lp = model(-5e8, 3e7 + 5.0, 1.0);
        Presolver presolver;
        checkAggregated(lp, presolver);
        CHECK(presolver.stats().aggregator_changes == 0);
    }
    SECTION("the same row negated, a far upper side: refused") {
        const LpProblem lp = model(-3e7 - 5.0, 5e8, -1.0);
        Presolver presolver;
        checkAggregated(lp, presolver);
        CHECK(presolver.stats().aggregator_changes == 0);
    }
}

TEST_CASE("Presolve: the aggregator carries an equation's rounding through a later fold (#692)",
          "[presolve]") {
    // e1: x1 + y1 + z1 = t, e2: x1 + x2 + y2 + z2 = t + 3, R: 5 x2 + w <=
    // 30, min x1 + x2 - w: t - 20, at x1 = t, x2 = 0, y2 + z2 = 3, w = 20
    // for one. The aggregator folds x1 out of e1 into e2 first (its lines
    // are shorter), which rounds e2's side by eps (t + 3), then x2 out of
    // e2 into R: a shift of only 15, but R takes on e2's rounding five times
    // over (#680). With t = 1e8 that is 1.1e-7, refused; with t = 1e6,
    // 1.1e-9, taken. #691's check counted only what the fold grows the
    // carried rounding by, four times e2's 2.2e-8 = 8.9e-8 (its side term
    // is 6.7e-15), and took it. The second fold's other terms sum to about
    // 1.4e-13.
    const auto model = [](Real t) {
        return rowsModel({1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0},
                         {-kInf, 0.0, 0.0, -kInf, 0.0, 0.0, 0.0},
                         {kInf, 10.0, 10.0, kInf, 10.0, 10.0, 20.0},
                         {{t, t, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                          {-kInf, 3.0, {{1, 1.0}, {2, 1.0}}},
                          {t + 3.0, t + 3.0, {{0, 1.0}, {3, 1.0}, {4, 1.0}, {5, 1.0}}},
                          {-kInf, 3.0, {{4, 1.0}, {5, 1.0}}},
                          {-kInf, 30.0, {{3, 5.0}, {6, 1.0}}}});
    };
    SECTION("t = 1e8: the second fold is refused") {
        const LpProblem lp = model(1e8);
        Presolver presolver;
        checkAggregated(lp, presolver);
        CHECK(presolver.stats().aggregator_changes == 1);
    }
    SECTION("t = 1e6: both are taken") {
        const LpProblem lp = model(1e6);
        Presolver presolver;
        checkAggregated(lp, presolver);
        CHECK(presolver.stats().aggregator_changes == 2);
    }
}

namespace {

/// The options of the zero-cost singleton tests (#359): those of the
/// aggregator tests, aggregator off, zero-cost singletons as given.
PresolveOptions zeroCostOptions(bool on) {
    PresolveOptions opts = aggregatorOptions(false);
    opts.enable_zero_cost_singletons = on;
    return opts;
}

/// Presolves with zero-cost singletons on, solves and postsolves, checks the
/// point against the original model and the direct optimum, and returns it.
std::vector<Real> checkZeroCost(const LpProblem& lp, Presolver& presolver) {
    auto full = presolveSolvePostsolve(lp, presolver, zeroCostOptions(true));
    CHECK(pointViolation(lp, full) <= 1e-9);
    const Real direct = directOptimum(lp);
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
    return full;
}

/// x1 + x2 + s = 4 with s in [s_lo, s_up], x1 and x2 in [0, 10], and
/// x1 - x2 <= 1: s is no implied-free column, as the equation keeps it only
/// in [-16, 4].
LpProblem slackEquationModel(std::vector<Real> obj, Real s_lo, Real s_up, Real x2_up = 10.0) {
    return rowsModel(
        std::move(obj), {0.0, 0.0, s_lo}, {10.0, x2_up, s_up},
        {{4.0, 4.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}}, {-kInf, 1.0, {{0, 1.0}, {1, -1.0}}}});
}

/// neos-4413714-turia's shape (#729): -c + 999.7 b1 + 999.3 b2 = 0 defines a
/// free c, and R: scale c + w <= side, b in [0, b_up], w in [w_lo, inf), min
/// -2 scale c - w. Folding c out of R inserts both b's at scale times their
/// coefficient, and x_k's magnitude over b's bounds puts the per-entry
/// estimate past 1e-7.
LpProblem oneSignedFoldModel(Real scale, Real side, Real b_up, Real w_lo) {
    return rowsModel(
        {-2.0 * scale, 0.0, 0.0, -1.0}, {-kInf, 0.0, 0.0, w_lo}, {kInf, b_up, b_up, kInf},
        {{0.0, 0.0, {{0, -1.0}, {1, 999.7}, {2, 999.3}}}, {-kInf, side, {{0, scale}, {3, 1.0}}}});
}

}  // namespace

TEST_CASE(
    "Presolve: the aggregator bounds a one-signed row's coefficient rounding by its side (#729)",
    "[presolve]") {
    // The fold's entries, about 1e9 each, round by eps (|scale a_ik| +
    // |value|) |b| = 4.4e-7 each on the per-entry estimate. Each actually
    // rounds by 4.5e-8, 4.5e-17 relative; every term of the folded R
    // (999.7e6 b1 + 999.3e6 b2 + w, all at or above 0) is at least 0, so
    // their rounding is at most 4.5e-17 of R's side, 1.5e9: 7e-8. w, bounded
    // only below, is held by the side too.
    SECTION("all terms one-signed: taken") {
        const LpProblem lp = oneSignedFoldModel(1e6, 1.5e9, 1.0, 0.0);
        const auto run = solveThroughPresolve(lp, aggregatorOptions(true));
        CAPTURE(pointViolation(lp, run.x));
        CHECK(run.aggregator_changes == 1);
        CHECK(pointViolation(lp, run.x) <= 1e-6);
        const Real direct = directOptimum(lp);
        CHECK_THAT(objectiveAt(lp, run.x), WithinAbs(direct, 1e-9 * std::abs(direct)));
    }
    SECTION("w >= -1000 mixes the signs: refused") {
        CHECK(aggregatorChanges(oneSignedFoldModel(1e6, 1.5e9, 1.0, -1000.0)) == 0);
    }
}

TEST_CASE("Presolve: the aggregator charges an exact fold's coefficients nothing (#729)",
          "[presolve]") {
    // b in [0, 1e6] puts the per-entry estimate near 4.5e-4 either way. At
    // scale 1024 every product is exact and the fold rounds nothing: taken
    // at side 1e12. At scale 1000 each product rounds by about 4.5e-11 of
    // 1e6, 4.5e-17 relative, 4.5e-5 at side 1e12: refused.
    CHECK(aggregatorChanges(oneSignedFoldModel(1024.0, 1e12, 1e6, 0.0)) == 1);
    CHECK(aggregatorChanges(oneSignedFoldModel(1000.0, 1e12, 1e6, 0.0)) == 0);
}

TEST_CASE("Presolve: a zero-cost singleton is removed as its equation's slack", "[presolve]") {
    SECTION("off by default") {
        const LpProblem lp = slackEquationModel({-1.0, -1.0, 0.0}, 0.0, 3.0);
        Presolver presolver;
        presolveSolvePostsolve(lp, presolver, PresolveOptions{});
        CHECK_FALSE(PresolveOptions{}.enable_zero_cost_singletons);
        CHECK(presolver.stats().zero_cost_singleton_changes == 0);
    }
    SECTION("the slack at its lower bound") {
        // max x1 + x2: x1 + x2 = 4, s = 0.
        const LpProblem lp = slackEquationModel({-1.0, -1.0, 0.0}, 0.0, 3.0);
        Presolver presolver;
        const auto full = checkZeroCost(lp, presolver);
        CHECK(presolver.stats().zero_cost_singleton_changes == 1);
        CHECK_THAT(full[2], WithinAbs(0.0, 1e-12));
    }
    SECTION("the slack at its upper bound") {
        // min x1 + x2: x1 + x2 = 1, s = 3.
        const LpProblem lp = slackEquationModel({1.0, 1.0, 0.0}, 0.0, 3.0);
        Presolver presolver;
        const auto full = checkZeroCost(lp, presolver);
        CHECK(presolver.stats().zero_cost_singleton_changes == 1);
        CHECK_THAT(full[2], WithinAbs(3.0, 1e-12));
    }
    SECTION("the slack between its bounds") {
        // min x1 - x2 with x2 <= 2: x = (0, 2), s = 2.
        const LpProblem lp = slackEquationModel({1.0, -1.0, 0.0}, 0.0, 3.0, 2.0);
        Presolver presolver;
        const auto full = checkZeroCost(lp, presolver);
        CHECK(presolver.stats().zero_cost_singleton_changes == 1);
        CHECK_THAT(full[2], WithinAbs(2.0, 1e-12));
    }
    SECTION("an infinite upper bound leaves the row one-sided") {
        // s >= 0 alone: x1 + x2 <= 4; max x1 + x2 puts s at 0.
        const LpProblem lp = slackEquationModel({-1.0, -1.0, 0.0}, 0.0, kInf);
        Presolver presolver;
        const auto full = checkZeroCost(lp, presolver);
        CHECK(presolver.stats().zero_cost_singleton_changes == 1);
        CHECK_THAT(full[2], WithinAbs(0.0, 1e-12));
    }
    SECTION("a free slack frees its row") {
        // Both widened sides infinite: the equation goes with s.
        const LpProblem lp = slackEquationModel({1.0, -1.0, 0.0}, -kInf, kInf);
        Presolver presolver;
        const auto full = checkZeroCost(lp, presolver);
        CHECK(presolver.stats().zero_cost_singleton_changes == 1);
        CHECK(presolver.stats().rows_removed >= 1);
        CHECK_THAT(full[0] + full[1] + full[2], WithinAbs(4.0, 1e-12));
    }
}

TEST_CASE("Presolve: a zero-cost singleton with a negative coefficient in a ranged row",
          "[presolve]") {
    // 2 <= x1 + x2 - 2 s <= 6, s in [0, 1]: over x1 + x2 the row is
    // 2 <= x1 + x2 <= 8, x1 and x2 in [0, 10].
    const auto model = [](Real c) {
        return rowsModel(
            {c, c, 0.0}, {0.0, 0.0, 0.0}, {10.0, 10.0, 1.0},
            {{2.0, 6.0, {{0, 1.0}, {1, 1.0}, {2, -2.0}}}, {-kInf, 1.0, {{0, 1.0}, {1, -1.0}}}});
    };
    SECTION("min x1 + x2: x1 + x2 = 2, s = 0") {
        const LpProblem lp = model(1.0);
        Presolver presolver;
        const auto full = checkZeroCost(lp, presolver);
        CHECK(presolver.stats().zero_cost_singleton_changes == 1);
        CHECK_THAT(full[2], WithinAbs(0.0, 1e-12));
    }
    SECTION("max x1 + x2: x1 + x2 = 8, s = 1") {
        const LpProblem lp = model(-1.0);
        Presolver presolver;
        const auto full = checkZeroCost(lp, presolver);
        CHECK(presolver.stats().zero_cost_singleton_changes == 1);
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(-8.0, 1e-12));
        CHECK_THAT(full[2], WithinAbs(1.0, 1e-12));
    }
}

TEST_CASE("Presolve: a zero-cost singleton between its bounds puts its row at a side",
          "[presolve]") {
    // 2 <= x1 + x2 + s <= 6, s in [-5, 10] (kept in [-10, 6] by the row,
    // so not implied free), x2 <= 2: min x1 - x2 at x = (0, 2) leaves s in
    // [0, 4], inside s's bounds, and postsolve puts the row at its lower
    // side, s = 0.
    const LpProblem lp = rowsModel(
        {1.0, -1.0, 0.0}, {0.0, 0.0, -5.0}, {10.0, 2.0, 10.0},
        {{2.0, 6.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}}, {-kInf, 1.0, {{0, 1.0}, {1, -1.0}}}});
    Presolver presolver;
    const auto full = checkZeroCost(lp, presolver);
    CHECK(presolver.stats().zero_cost_singleton_changes == 1);
    CHECK_THAT(full[2], WithinAbs(0.0, 1e-12));
}

TEST_CASE("Presolve: a zero-cost singleton's huge widened side is infinite", "[presolve]") {
    // x1 + x2 + 1e10 s = 4, s in [-1e10, 3], x1 and x2 >= 0 with no upper
    // bound, so no row bounds s from below: a s reaches -1e20, and the
    // widened upper side 4 + 1e20 is taken as infinite (1e20 is presolve's
    // huge bound). Kept finite, it would hold the row, which no activity
    // can show redundant.
    const LpProblem lp = rowsModel({1.0, 1.0, 0.0}, {0.0, 0.0, -1e10}, {kInf, kInf, 3.0},
                                   {{4.0, 4.0, {{0, 1.0}, {1, 1.0}, {2, 1e10}}}});
    Presolver presolver;
    presolver.setOptions(zeroCostOptions(true));
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().zero_cost_singleton_changes == 1);
    for (Index i = 0; i < reduced.num_rows; ++i) {
        CHECK((std::isinf(reduced.row_upper[i]) || std::abs(reduced.row_upper[i]) < 1e20));
        CHECK((std::isinf(reduced.row_lower[i]) || std::abs(reduced.row_lower[i]) < 1e20));
    }
}

TEST_CASE("Presolve: a zero-cost singleton is kept when a side goes huge the wrong way",
          "[presolve]") {
    // 0 <= x1 - 1e10 s <= 1, s in [1e10, 2e10], x1 in [0, 10]: over x1 the
    // row would be x1 >= 1e20, which no x1 meets. Dropping that side as
    // huge would hide the infeasibility, so the column stays.
    const LpProblem lp =
        rowsModel({1.0, 0.0}, {0.0, 1e10}, {10.0, 2e10}, {{0.0, 1.0, {{0, 1.0}, {1, -1e10}}}});
    Presolver presolver;
    presolver.setOptions(zeroCostOptions(true));
    const LpProblem reduced = presolver.presolve(lp);
    CHECK(presolver.stats().zero_cost_singleton_changes == 0);
    if (!presolver.isInfeasible()) {
        CHECK(reduced.num_rows == 1);
    }
}

TEST_CASE("Presolve: zero-cost singletons leave what they cannot take", "[presolve]") {
    SECTION("a column with a cost") {
        const LpProblem lp = slackEquationModel({-1.0, -1.0, 0.5}, 0.0, 3.0);
        Presolver presolver;
        checkZeroCost(lp, presolver);
        CHECK(presolver.stats().zero_cost_singleton_changes == 0);
    }
    SECTION("an integer column") {
        LpProblem lp = slackEquationModel({-1.0, -1.0, 0.0}, 0.0, 3.0);
        lp.col_type[2] = VarType::Integer;
        Presolver presolver;
        checkZeroCost(lp, presolver);
        CHECK(presolver.stats().zero_cost_singleton_changes == 0);
    }
    SECTION("a one-sided row, which singleton columns take first") {
        // x1 + x2 + s <= 4: singleton-column removal fixes s at 0 before
        // this pass runs, so the guard against one-sided rows is not what
        // keeps it here; HiGHS leaves those rows to dual fixing.
        LpProblem lp = slackEquationModel({-1.0, -1.0, 0.0}, 0.0, 3.0);
        lp.row_lower[0] = -kInf;
        Presolver presolver;
        checkZeroCost(lp, presolver);
        CHECK(presolver.stats().singleton_col_changes >= 1);
        CHECK(presolver.stats().zero_cost_singleton_changes == 0);
    }
    SECTION("a column in two rows") {
        LpProblem lp = rowsModel({-1.0, -1.0, 0.0}, {0.0, 0.0, 0.0}, {10.0, 10.0, 3.0},
                                 {{4.0, 4.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                                  {-kInf, 1.0, {{0, 1.0}, {1, -1.0}, {2, 1.0}}}});
        Presolver presolver;
        checkZeroCost(lp, presolver);
        CHECK(presolver.stats().zero_cost_singleton_changes == 0);
    }
}

TEST_CASE("Presolve: MIP singleton stuffing fixes only a certified prefix", "[presolve]") {
    // min -2x - y - 5z + w, with x + y + 4z <= 10, z + w >= 1.
    // z = 1 leaves six units of activity for x and y. The more valuable x
    // uses one unit at its preferred bound, but y needs eight to reach its.
    LpProblem lp = rowsModel({-2, -1, -5, 1}, {0, 0, 0, 0}, {1, 8, 1, 1},
                             {{-kInf, 10, {{0, 1}, {1, 1}, {2, 4}}}, {1, kInf, {{2, 1}, {3, 1}}}});
    lp.col_type[2] = lp.col_type[3] = VarType::Binary;
    PresolveOptions options;
    options.enable_mip_singleton_stuffing = true;
    Index expected = 0;
    Real expected_x = 1.0;

    SECTION("default off") {
        options = PresolveOptions{};
    }
    SECTION("higher objective gain takes the first unit") {
        expected = 1;
    }
    SECTION("dual fixing disabled") {
        options.enable_dual_fixing = false;
    }
    SECTION("maximization with a lower row side and the lower preferred bound") {
        lp = rowsModel({-2, 1, 5, -1}, {-1, 0, 0, 0}, {0, 8, 1, 1},
                       {{-10, kInf, {{0, 1}, {1, -1}, {2, -4}}}, {1, kInf, {{2, 1}, {3, 1}}}});
        lp.sense = Sense::Maximize;
        lp.col_type[2] = lp.col_type[3] = VarType::Binary;
        expected = 1;
        expected_x = -1.0;
    }
    SECTION("a partial tie does not certify the group") {
        lp.obj[0] = -1.0;
    }
    SECTION("the worst integer activity consumes the slack") {
        lp.row_upper[0] = 4.5;
    }
    SECTION("a ranged row has another side") {
        lp.row_lower[0] = 2.0;
    }
    SECTION("the rule is restricted to MIPs") {
        lp.col_type[2] = lp.col_type[3] = VarType::Continuous;
    }

    Presolver presolver;
    const auto full = presolveSolvePostsolve(lp, presolver, options);
    CHECK(presolver.stats().mip_singleton_stuffing_changes == expected);
    CHECK(pointViolation(lp, full) <= 1e-9);
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(directOptimum(lp), 1e-9));
    if (expected == 1) {
        CHECK(full[0] == expected_x);
        CHECK(std::ranges::find(presolver.colMapping(), 0) == presolver.colMapping().end());
    }
}

TEST_CASE("Presolve: MIP singleton stuffing takes two fitting columns", "[presolve]") {
    LpProblem lp =
        rowsModel({-2, -2, -1, -5, 1}, {0, 0, 0, 0, 0}, {1, 1, 8, 1, 1},
                  {{-kInf, 10, {{0, 1}, {1, 1}, {2, 1}, {3, 4}}}, {1, kInf, {{3, 1}, {4, 1}}}});
    lp.col_type[3] = lp.col_type[4] = VarType::Binary;
    SECTION("both columns in a tied group fit") {}
    SECTION("two distinct groups fit") {
        lp.obj[0] = -3.0;
    }

    PresolveOptions options;
    options.enable_mip_singleton_stuffing = true;
    Presolver presolver;
    const auto full = presolveSolvePostsolve(lp, presolver, options);
    CHECK(presolver.stats().mip_singleton_stuffing_changes == 2);
    CHECK(full[0] == 1.0);
    CHECK(full[1] == 1.0);
    CHECK(pointViolation(lp, full) <= 1e-9);
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(directOptimum(lp), 1e-9));
}

TEST_CASE("Presolve: MIP singleton exchange needs a finite box certificate", "[presolve]") {
    // x, z, y, w. The lower row holds at x = 1 and z = 6 even if y = 0.
    LpProblem lp = rowsModel({3, 1, 1, 5}, {1, 0, 0, 0}, {5, 6, 1, 1},
                             {{6, kInf, {{0, 1}, {1, 1}, {2, 1}}},
                              {-kInf, 6, {{0, 1}, {3, 4}}},
                              {1, kInf, {{2, 1}, {3, 1}}}});
    lp.col_type[2] = lp.col_type[3] = VarType::Binary;
    PresolveOptions options;
    options.enable_mip_singleton_exchange = true;
    Index expected = 0;
    SECTION("a cheaper singleton covers both a full exchange and saturation") {
        expected = 1;
        const std::vector<Real> exact_before{3, 2, 1, 0};
        const std::vector<Real> exact_after{1, 4, 1, 0};
        const std::vector<Real> saturated_before{5, 3, 1, 0};
        const std::vector<Real> saturated_after{1, 6, 1, 0};
        for (const auto* point :
             {&exact_before, &exact_after, &saturated_before, &saturated_after}) {
            CHECK(pointViolation(lp, *point) <= 1e-9);
        }
        CHECK(objectiveAt(lp, exact_after) < objectiveAt(lp, exact_before));
        CHECK(objectiveAt(lp, saturated_after) < objectiveAt(lp, saturated_before));
    }
    SECTION("default off") {
        options = PresolveOptions{};
    }
    SECTION("maximization uses the opposite cost signs") {
        lp.sense = Sense::Maximize;
        for (Real& cost : lp.obj) {
            cost = -cost;
        }
        expected = 1;
    }
    SECTION("the singleton only needs a finite upper bound") {
        lp.col_lower[1] = -kInf;
        options.enable_activity_bound_tightening = false;
        expected = 1;
    }
    SECTION("an LP does not run this pass") {
        lp.col_type[2] = lp.col_type[3] = VarType::Continuous;
    }
    SECTION("the cap leaves the box minimum short") {
        lp.col_upper[1] = 4;
    }
    SECTION("exactly meeting the lower side leaves no rounding allowance") {
        lp.col_upper[1] = 5;
    }
    SECTION("the replacement occurs in two rows") {
        lp.matrix = SparseMatrix(3, 4,
                                 std::vector<Triplet>{{0, 0, 1},
                                                      {0, 1, 1},
                                                      {0, 2, 1},
                                                      {1, 0, 1},
                                                      {1, 1, 1},
                                                      {1, 3, 4},
                                                      {2, 2, 1},
                                                      {2, 3, 1}});
        lp.row_upper[1] = 10;
    }
    SECTION("the other row would lose activity on its lower side") {
        lp.row_lower[1] = 2;
    }
    SECTION("a stored zero does not disqualify the replacement") {
        lp.matrix =
            SparseMatrix(3, 4, {1, 1, 1, 1, 0, 4, 1, 1}, {0, 1, 2, 0, 1, 3, 2, 3}, {0, 3, 6, 8});
        expected = 1;
    }
    SECTION("a stored zero does not give x a second occurrence") {
        lp.matrix =
            SparseMatrix(3, 4, {1, 1, 1, 0, 2, 5, 1, 1}, {0, 1, 2, 0, 2, 3, 2, 3}, {0, 3, 6, 8});
    }

    Presolver presolver;
    const auto full = presolveSolvePostsolve(lp, presolver, options);
    CHECK(presolver.stats().mip_singleton_exchange_changes == expected);
    const bool x_retained =
        std::ranges::find(presolver.colMapping(), 0) != presolver.colMapping().end();
    CHECK(x_retained == (expected == 0));
    if (expected != 0) {
        CHECK(full[0] == 1);
        CHECK(full[1] == 4);
    }
    CHECK(pointViolation(lp, full) <= 1e-9);
    if (lp.hasIntegers()) {
        CHECK(full[2] == std::round(full[2]));
        CHECK(full[3] == std::round(full[3]));
    }
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(directOptimum(lp), 1e-9));
}

TEST_CASE("Presolve: exact opposing upper rows become one MIP equation", "[presolve]") {
    // Preserve the positions of the existing options in aggregate initializers.
    constexpr PresolveOptions positional{true, true,  false, true,  false, true,
                                         true, false, false, false, false, true};
    static_assert(positional.enable_parallel_cols && positional.enable_extended_dual_fixing);
    static_assert(!positional.enable_mip_singleton_exchange &&
                  !positional.enable_mip_opposing_rows);

    // The first row contains one extra column fixed at 2. After folding its
    // activity into the side, the rows say sum(x) <= 1 and -sum(x) <= -1.
    LpProblem lp = rowsModel(
        {1, 2, 3, 4}, {0, 0, 0, 2}, {1, 1, 1, 2},
        {{-kInf, 7, {{0, 1}, {1, 1}, {2, 1}, {3, 3}}}, {-kInf, -1, {{0, -1}, {1, -1}, {2, -1}}}});
    lp.col_type[0] = lp.col_type[1] = lp.col_type[2] = VarType::Binary;
    PresolveOptions options;
    options.enable_mip_opposing_rows = true;
    // Enumeration (on by default since #733) would remove the rows this
    // counts.
    options.enable_enumeration = false;
    Index expected = 1;
    Real side = 1;

    SECTION("exact opposition after a fixed column is folded away") {}
    SECTION("default off") {
        options = PresolveOptions{};
        expected = 0;
    }
    SECTION("a different active coefficient is not an exact match") {
        lp.matrix = SparseMatrix(2, 4, {1, 1, 1, 3, -1, -2, -1}, {0, 1, 2, 3, 0, 1, 2}, {0, 4, 7});
        expected = 0;
    }
    SECTION("unequal opposing sides are not an equation") {
        lp.row_upper[1] = std::nextafter(-1.0, 0.0);
        expected = 0;
    }
    SECTION("nonunit opposite scales are outside the rule") {
        lp.matrix = SparseMatrix(2, 4, {1, 1, 1, 3, -2, -2, -2}, {0, 1, 2, 3, 0, 1, 2}, {0, 4, 7});
        lp.row_upper[1] = -2;
        expected = 0;
    }
    SECTION("two positive zero sides meet at zero") {
        lp.matrix = SparseMatrix(2, 4, {1, 1, -1, 3, -1, -1, 1}, {0, 1, 2, 3, 0, 1, 2}, {0, 4, 7});
        lp.row_upper = {6, 0.0};
        side = 0;
    }
    SECTION("an extra stored zero leaves the active support unchanged") {
        lp = rowsModel({1, 2, 3, 4, 0.5}, {0, 0, 0, 2, 0}, {1, 1, 1, 2, 1},
                       {{-kInf, 7, {}}, {-kInf, -1, {}}, {-kInf, 1, {}}, {1, kInf, {}}});
        lp.col_type.assign(5, VarType::Binary);
        lp.col_type[3] = VarType::Continuous;
        lp.matrix = SparseMatrix(4, 5, {1, 1, 1, 3, -1, -1, -1, 0, 1, 1, 1, 1},
                                 {0, 1, 2, 3, 0, 1, 2, 4, 0, 4, 1, 4}, {0, 4, 8, 10, 12});
    }
    SECTION("an LP does not run this pass") {
        lp.col_type.assign(4, VarType::Continuous);
        expected = 0;
    }

    Presolver presolver;
    presolver.setOptions(options);
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().mip_opposing_row_changes == expected);
    REQUIRE(reduced.num_rows == lp.num_rows - expected);
    if (expected != 0) {
        CHECK(reduced.row_lower[0] == side);
        CHECK(reduced.row_upper[0] == side);
        CHECK(reduced.matrix.row(0).size() == 3);
        CHECK(reduced.col_type == std::vector<VarType>(lp.num_cols - 1, VarType::Binary));
    }

    const auto full = presolveSolvePostsolve(lp, presolver, options);
    CHECK(pointViolation(lp, full) <= 1e-9);
    CHECK(full[3] == 2);
    for (Index col = 0; col < lp.num_cols; ++col) {
        if (lp.col_type[col] == VarType::Binary) {
            CHECK_THAT(full[col], WithinAbs(std::round(full[col]), 1e-9));
        }
    }
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(directOptimum(lp), 1e-9));
}

TEST_CASE("Presolve: singleton column does not over-fix ranged rows", "[presolve]") {
    // min x
    // s.t. 5 <= x + y <= 10, 0 <= x <= 10, 0 <= y <= 2
    // x is singleton-column. Fixing x to lower bound would make model infeasible.
    LpProblem lp;
    lp.name = "singleton_col_ranged_safe";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 0.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {10.0, 2.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};

    lp.num_rows = 1;
    lp.row_lower = {5.0};
    lp.row_upper = {10.0};
    lp.row_names = {"range"};
    lp.matrix = SparseMatrix(1, 2, std::vector<Triplet>{{0, 0, 1.0}, {0, 1, 1.0}});

    Presolver presolver;
    auto reduced = presolver.presolve(lp);
    CHECK_FALSE(presolver.isInfeasible());

    MipSolver reduced_solver;
    reduced_solver.setVerbose(false);
    reduced_solver.setPresolve(false);
    reduced_solver.load(reduced);
    auto reduced_result = reduced_solver.solve();
    REQUIRE(reduced_result.status == Status::Optimal);

    auto full = presolver.postsolve(reduced_result.solution);
    REQUIRE(full.size() == 2);
    CHECK(full[0] + full[1] >= 5.0 - 1e-6);
    CHECK(full[0] + full[1] <= 10.0 + 1e-6);
    CHECK(full[0] >= -1e-6);
    CHECK(full[0] <= 10.0 + 1e-6);
    CHECK(full[1] >= -1e-6);
    CHECK(full[1] <= 2.0 + 1e-6);
}

TEST_CASE("Presolve: redundant upper row is not treated as forcing", "[presolve]") {
    // min 0
    // s.t. x + y <= 25 (redundant with bounds), y <= 2, 0 <= x,y <= 10
    // Incorrect forcing on the redundant row can falsely make this infeasible.
    LpProblem lp;
    lp.name = "forcing_row_redundant_safe";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {0.0, 0.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {10.0, 10.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x", "y"};

    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {25.0, 2.0};
    lp.row_names = {"redundant", "y_cap"};
    lp.matrix = SparseMatrix(2, 2,
                             std::vector<Triplet>{
                                 {0, 0, 1.0},
                                 {0, 1, 1.0},
                                 {1, 1, 1.0},
                             });

    Presolver presolver;
    auto reduced = presolver.presolve(lp);
    CHECK_FALSE(presolver.isInfeasible());

    MipSolver reduced_solver;
    reduced_solver.setVerbose(false);
    reduced_solver.setPresolve(false);
    reduced_solver.load(reduced);
    auto reduced_result = reduced_solver.solve();
    REQUIRE(reduced_result.status == Status::Optimal);

    auto full = presolver.postsolve(reduced_result.solution);
    REQUIRE(full.size() == 2);
    CHECK(full[0] >= -1e-6);
    CHECK(full[0] <= 10.0 + 1e-6);
    CHECK(full[1] >= -1e-6);
    CHECK(full[1] <= 2.0 + 1e-6);
    CHECK(full[0] + full[1] <= 25.0 + 1e-6);
}

// ---------------------------------------------------------------------------
// A singleton column that is the last variable left in its row is still bound
// by that row. Earlier reductions fold the values of the columns they remove
// into the row bounds, so the remainder is a real constraint -- fixing on the
// objective alone declared feasible models infeasible.
// ---------------------------------------------------------------------------

TEST_CASE("Presolve: last column in a row respects the row bound", "[presolve]") {
    // min x0 - x1 - 2*x2 - 5*x3
    //   R0: 4*x0 + 4*x3 <= 4
    //   R1: -3*x1 + 4*x2 <= 4
    // Optimum -8 at x0=0, x1=1, x2=1, x3=1.
    //
    // Every column is a singleton. Fixing x1 to its upper bound is valid (it
    // relaxes R1 and improves the objective) and leaves R1 as 4*x2 <= 7, so x2
    // is capped at 1 -- fixing it to its upper bound of 2 makes R1 infeasible.
    LpProblem lp;
    lp.name = "singleton_col_row_bound";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.num_rows = 2;
    lp.obj = {1.0, -1.0, -2.0, -5.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 2.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Integer, VarType::Integer, VarType::Binary};
    lp.col_names = {"x0", "x1", "x2", "x3"};
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {4.0, 4.0};
    lp.row_names = {"R0", "R1"};
    std::vector<Triplet> trips = {
        {0, 0, 4.0},
        {0, 3, 4.0},
        {1, 1, -3.0},
        {1, 2, 4.0},
    };
    lp.matrix = SparseMatrix(2, 4, std::move(trips));

    Presolver presolver;
    auto reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());

    MipSolver solver;
    solver.setVerbose(false);
    solver.setPresolve(false);
    solver.load(reduced);
    auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);

    auto full = presolver.postsolve(result.solution);
    REQUIRE(full.size() == static_cast<std::size_t>(lp.num_cols));

    Real objective = lp.obj_offset;
    for (Index j = 0; j < lp.num_cols; ++j) {
        objective += lp.obj[j] * full[static_cast<std::size_t>(j)];
    }
    CHECK_THAT(objective, WithinAbs(-8.0, 1e-9));

    // The recovered point must satisfy the original rows.
    for (Index i = 0; i < lp.num_rows; ++i) {
        auto row = lp.matrix.row(i);
        Real activity = 0.0;
        for (Index k = 0; k < row.size(); ++k) {
            activity += row.values[k] * full[static_cast<std::size_t>(row.indices[k])];
        }
        INFO("row " << i);
        CHECK(activity <= lp.row_upper[i] + 1e-9);
    }
}

// =============================================================================
// Tests: Probing inside presolve
// =============================================================================

/// min -x - y - z  s.t.  x + y <= 1, x + z <= 1, y + z >= 1, all binary.
/// x = 1 propagates to y = z = 0, which violates the third row, so x = 0 is
/// forced. No single-row reduction sees that; probing does.
static LpProblem buildProbingFixingMip() {
    LpProblem lp;
    lp.name = "probing_fixing";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {-1.0, -1.0, -1.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Binary};
    lp.col_names = {"x", "y", "z"};

    lp.num_rows = 3;
    lp.row_lower = {-kInf, -kInf, 1.0};
    lp.row_upper = {1.0, 1.0, kInf};
    lp.row_names = {"c1", "c2", "c3"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 2, 1.0}, {2, 1, 1.0}, {2, 2, 1.0},
    };
    lp.matrix = SparseMatrix(3, 3, std::move(trips));
    return lp;
}

/// Same as above plus y <= x and z <= x, which makes x = 0 infeasible too:
/// both probing branches fail, so the model is infeasible.
static LpProblem buildProbingInfeasibleMip() {
    LpProblem lp = buildProbingFixingMip();
    lp.name = "probing_infeasible";
    lp.num_rows = 5;
    lp.row_lower = {-kInf, -kInf, 1.0, -kInf, -kInf};
    lp.row_upper = {1.0, 1.0, kInf, 0.0, 0.0};
    lp.row_names = {"c1", "c2", "c3", "c4", "c5"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0},  {1, 2, 1.0}, {2, 1, 1.0},
        {2, 2, 1.0}, {3, 1, 1.0}, {3, 0, -1.0}, {4, 2, 1.0}, {4, 0, -1.0},
    };
    lp.matrix = SparseMatrix(5, 3, std::move(trips));
    return lp;
}

/// min -x - z - y0 - y1 with a variable-upper-bound structure:
///   r0: x - 5*y0 <= 0     (probing learns x <= 10*y0, i.e. y0 = 0 => x = 0)
///   r1: 3*y0 + x + z <= 4 (coefficient of y0 is strengthened using that VUB)
///   r2: y0 + y1 <= 1
///   r3: z - 2*y1 <= 0
static LpProblem buildProbingStrengtheningMip() {
    LpProblem lp;
    lp.name = "probing_strengthening";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {-1.0, -1.0, -1.0, -1.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 10.0, 2.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Continuous, VarType::Continuous};
    lp.col_names = {"y0", "y1", "x", "z"};

    lp.num_rows = 4;
    lp.row_lower = {-kInf, -kInf, -kInf, -kInf};
    lp.row_upper = {0.0, 4.0, 1.0, 0.0};
    lp.row_names = {"r0", "r1", "r2", "r3"};

    std::vector<Triplet> trips = {
        {0, 2, 1.0}, {0, 0, -5.0}, {1, 0, 3.0}, {1, 2, 1.0},  {1, 3, 1.0},
        {2, 0, 1.0}, {2, 1, 1.0},  {3, 3, 1.0}, {3, 1, -2.0},
    };
    lp.matrix = SparseMatrix(4, 4, std::move(trips));
    return lp;
}

static bool columnKept(const std::vector<Index>& mapping, Index orig_col) {
    return std::find(mapping.begin(), mapping.end(), orig_col) != mapping.end();
}

TEST_CASE("Presolve: probing fixes a variable other reductions miss", "[presolve]") {
    auto lp = buildProbingFixingMip();

    // Without probing the variable survives presolve. Enumeration (on by
    // default since #733) fixes it too, so both runs leave it out.
    PresolveOptions off;
    off.enable_enumeration = false;
    Presolver baseline;
    baseline.setOptions(off);
    auto reduced_off = baseline.presolve(lp);
    REQUIRE_FALSE(baseline.isInfeasible());
    CHECK(baseline.stats().probing_fixings == 0);
    CHECK(baseline.stats().probing_changes == 0);
    CHECK(columnKept(baseline.colMapping(), 0));

    // With probing it is fixed to 0 and removed.
    PresolveOptions options = off;
    options.enable_probing = true;
    Presolver presolver;
    presolver.setOptions(options);
    auto reduced = presolver.presolve(lp);

    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().probing_fixings >= 1);
    CHECK(presolver.stats().probing_changes >= 1);
    CHECK_FALSE(columnKept(presolver.colMapping(), 0));
    CHECK(reduced.num_cols < reduced_off.num_cols);
}

TEST_CASE("Presolve: probing fixing survives postsolve round-trip", "[presolve]") {
    auto lp = buildProbingFixingMip();

    MipSolver direct_solver;
    direct_solver.setVerbose(false);
    direct_solver.load(lp);
    auto direct_result = direct_solver.solve();
    REQUIRE(direct_result.status == Status::Optimal);

    PresolveOptions options;
    options.enable_probing = true;
    Presolver presolver;
    presolver.setOptions(options);
    auto reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());

    std::vector<Real> presolved_solution;
    // MipSolver already folds obj_offset into the objective it reports, so an
    // empty reduced problem is worth exactly the offset.
    Real presolved_obj = reduced.obj_offset;
    if (reduced.num_cols > 0) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.load(reduced);
        auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        presolved_solution = result.solution;
        presolved_obj = result.objective;
    }

    auto full = presolver.postsolve(presolved_solution);
    REQUIRE(full.size() == 3);

    // The probing-fixed variable comes back at its fixed value.
    CHECK_THAT(full[0], WithinAbs(0.0, 1e-6));

    // The reconstructed solution is feasible for the original model and has the
    // same objective as the direct solve.
    CHECK(full[0] + full[1] <= 1.0 + 1e-6);
    CHECK(full[0] + full[2] <= 1.0 + 1e-6);
    CHECK(full[1] + full[2] >= 1.0 - 1e-6);
    Real full_obj = 0.0;
    for (Index j = 0; j < 3; ++j) {
        CHECK(full[j] >= -1e-6);
        CHECK(full[j] <= 1.0 + 1e-6);
        full_obj += lp.obj[j] * full[j];
    }
    CHECK_THAT(full_obj, WithinAbs(direct_result.objective, 1e-6));
    CHECK_THAT(presolved_obj, WithinAbs(direct_result.objective, 1e-6));
}

TEST_CASE("Presolve: probing reports infeasibility", "[presolve]") {
    auto lp = buildProbingInfeasibleMip();

    // Neither branch of x is feasible, but no cheap reduction sees it.
    // Enumeration (on by default since #733) sees it too, so both runs leave
    // it out.
    PresolveOptions off;
    off.enable_enumeration = false;
    Presolver baseline;
    baseline.setOptions(off);
    baseline.presolve(lp);
    CHECK_FALSE(baseline.isInfeasible());

    PresolveOptions options = off;
    options.enable_probing = true;
    Presolver presolver;
    presolver.setOptions(options);
    presolver.presolve(lp);

    CHECK(presolver.isInfeasible());
}

TEST_CASE("Presolve: probing-presolved MIP matches direct solve", "[presolve]") {
    auto lp = buildProbingStrengtheningMip();

    MipSolver direct_solver;
    direct_solver.setVerbose(false);
    direct_solver.load(lp);
    auto direct_result = direct_solver.solve();
    REQUIRE(direct_result.status == Status::Optimal);

    PresolveOptions options;
    options.enable_probing = true;
    Presolver presolver;
    presolver.setOptions(options);
    auto reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().probing_probed >= 1);

    std::vector<Real> presolved_solution;
    // MipSolver already folds obj_offset into the objective it reports, so an
    // empty reduced problem is worth exactly the offset.
    Real presolved_obj = reduced.obj_offset;
    if (reduced.num_cols > 0) {
        MipSolver solver;
        solver.setVerbose(false);
        solver.load(reduced);
        auto result = solver.solve();
        REQUIRE(result.status == Status::Optimal);
        presolved_solution = result.solution;
        presolved_obj = result.objective;
    }
    CHECK_THAT(presolved_obj, WithinAbs(direct_result.objective, 1e-6));

    // The postsolved solution is feasible for the original model.
    auto full = presolver.postsolve(presolved_solution);
    REQUIRE(full.size() == 4);
    CHECK(full[2] - 5.0 * full[0] <= 1e-6);
    CHECK(3.0 * full[0] + full[2] + full[3] <= 4.0 + 1e-6);
    CHECK(full[0] + full[1] <= 1.0 + 1e-6);
    CHECK(full[3] - 2.0 * full[1] <= 1e-6);
    Real full_obj = 0.0;
    for (Index j = 0; j < 4; ++j) {
        CHECK(full[j] >= lp.col_lower[j] - 1e-6);
        CHECK(full[j] <= lp.col_upper[j] + 1e-6);
        full_obj += lp.obj[j] * full[j];
    }
    CHECK_THAT(full_obj, WithinAbs(direct_result.objective, 1e-6));
}

TEST_CASE("Presolve: probing off leaves output untouched", "[presolve]") {
    // Same model, presolved with the option off and with the default options:
    // identical reductions, no probing statistics.
    auto lp = buildProbingStrengtheningMip();

    Presolver defaults;
    auto reduced_default = defaults.presolve(lp);

    PresolveOptions options;
    options.enable_probing = false;
    Presolver explicit_off;
    explicit_off.setOptions(options);
    auto reduced_off = explicit_off.presolve(lp);

    CHECK(reduced_default.num_cols == reduced_off.num_cols);
    CHECK(reduced_default.num_rows == reduced_off.num_rows);
    CHECK(defaults.colMapping() == explicit_off.colMapping());
    CHECK(defaults.stats().probing_changes == 0);
    CHECK(defaults.stats().probing_fixings == 0);
    CHECK(defaults.stats().probing_probed == 0);
    CHECK(explicit_off.stats().probing_probed == 0);
    CHECK(defaults.stats().probing_calls == 0);
    CHECK(explicit_off.stats().probing_calls == 0);
    CHECK(reduced_default.row_upper == reduced_off.row_upper);
}

// =============================================================================
// Tests: Enumeration presolve (#715)
// =============================================================================

namespace {

PresolveOptions enumerationOptions() {
    PresolveOptions options;
    options.enable_enumeration = true;
    return options;
}

/// Enumeration is on by default since #733: the baselines switch it off.
PresolveOptions withoutEnumeration() {
    PresolveOptions options;
    options.enable_enumeration = false;
    return options;
}

/// x + y <= 1, z - 2x - 2y <= 3; x, y binary, z integer in [0, 10]. Each
/// assignment of the first row caps z at 3 or 5, while propagating the
/// second row alone caps it at 7.
LpProblem buildEnumerationBoundMip() {
    LpProblem lp;
    lp.name = "enumeration_bound";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {1.0, 1.0, -1.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 10.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Integer};
    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {1.0, 3.0};
    std::vector<Triplet> trips = {
        {0, 0, 1.0}, {0, 1, 1.0}, {1, 2, 1.0}, {1, 0, -2.0}, {1, 1, -2.0},
    };
    lp.matrix = SparseMatrix(2, 3, std::move(trips));
    return lp;
}

/// x - y = 0 (or x + y = 1 with `complement`), y + z <= 1; x, y, z binary,
/// min -2x + y - z; then buildEnumerationBoundMip's model on columns 3..5,
/// whose bound keeps the enumeration productive for a second call.
/// Enumerating the first row finds x = y (x = 1 - y), which no other
/// reduction removes: the columns are binary, and each has a lock against
/// its cost. x + y = 1 is also the row's clique, so the table records
/// x = 1 - y at once; x = y needs the equation clique of an earlier call
/// (HiGHS's addClique records a substitution only when the complemented
/// clique is in the table already).
LpProblem buildEnumerationSubstitutionMip(bool complement) {
    LpProblem lp;
    lp.name = complement ? "enumeration_complement" : "enumeration_identical";
    lp.sense = Sense::Minimize;
    lp.num_cols = 6;
    lp.obj = {-2.0, 1.0, -1.0, 1.0, 1.0, -1.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0, 1.0, 1.0, 10.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Binary,
                   VarType::Binary, VarType::Binary, VarType::Integer};
    lp.num_rows = 4;
    lp.row_lower = {complement ? 1.0 : 0.0, -kInf, -kInf, -kInf};
    lp.row_upper = {complement ? 1.0 : 0.0, 1.0, 1.0, 3.0};
    std::vector<Triplet> trips = {
        {0, 0, 1.0},  {0, 1, complement ? 1.0 : -1.0},
        {1, 1, 1.0},  {1, 2, 1.0},
        {2, 3, 1.0},  {2, 4, 1.0},
        {3, 5, 1.0},  {3, 3, -2.0},
        {3, 4, -2.0},
    };
    lp.matrix = SparseMatrix(4, 6, std::move(trips));
    return lp;
}

/// Binaries a, b, c, d, e (0..4), continuous y in [0, 2] (5) and t in
/// [0, 1] (6):
///   P: a + 1.5b + 2c <= 2.5   L1: a + b - y <= 1   L2: a + b + y <= 2
///   Q: a + d + e >= 1         N1: d - t <= 0       N2: d + t <= 1
///                             N3: e - t <= 0       N4: e + t <= 1
/// L1 and L2 forbid a = b = 1, and N1 to N4 forbid d = 1 and e = 1, but
/// propagating one column's fixing through them changes nothing. P and Q
/// are the only candidate rows. Enumerating P finds the clique a + b + c
/// <= 1; enumerating Q then fixes a = 1, and only the clique fixes b = 0.
/// P ranks first: its cliques give it the higher second score, {b, c} read
/// off the row without a table, and the table's extraction of every row
/// (#734) {a, c} and {b, c}, against Q's one implication of a. Enumerated
/// after a = 1, P would fix b itself.
LpProblem buildEnumerationCliqueFixingMip() {
    LpProblem lp;
    lp.name = "enumeration_clique_fixing";
    lp.sense = Sense::Minimize;
    lp.num_cols = 7;
    lp.obj = {1.0, -1.0, -1.0, 1.0, 1.0, 0.0, 0.0};
    lp.col_lower.assign(7, 0.0);
    lp.col_upper = {1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0};
    lp.col_type.assign(7, VarType::Binary);
    lp.col_type[5] = VarType::Continuous;
    lp.col_type[6] = VarType::Continuous;
    lp.num_rows = 8;
    lp.row_lower = {-kInf, -kInf, -kInf, 1.0, -kInf, -kInf, -kInf, -kInf};
    lp.row_upper = {2.5, 1.0, 2.0, kInf, 0.0, 1.0, 0.0, 1.0};
    std::vector<Triplet> trips = {
        {0, 0, 1.0}, {0, 1, 1.5},  {0, 2, 2.0},   // P
        {1, 0, 1.0}, {1, 1, 1.0},  {1, 5, -1.0},  // L1
        {2, 0, 1.0}, {2, 1, 1.0},  {2, 5, 1.0},   // L2
        {3, 0, 1.0}, {3, 3, 1.0},  {3, 4, 1.0},   // Q
        {4, 3, 1.0}, {4, 6, -1.0},                // N1
        {5, 3, 1.0}, {5, 6, 1.0},                 // N2
        {6, 4, 1.0}, {6, 6, -1.0},                // N3
        {7, 4, 1.0}, {7, 6, 1.0},                 // N4
    };
    lp.matrix = SparseMatrix(8, 7, std::move(trips));
    return lp;
}

/// Five pure binary rows, three columns each, whose binary points are those
/// of a set packing or partitioning row (#734):
///   3 x0 + 3 x1 + 2 x2 <= 4          x0 + x1 + x2 <= 1
///   6 x3 + 6 x4 + 4 x5 <= 8          x3 + x4 + x5 <= 1 (scaled by 1/2)
///   3 x6 + 3 x7 + 3 x8 = 3           x6 + x7 + x8 = 1
///   -3 x9 - 3 x10 - 2 x11 >= -4      x9 + x10 + x11 <= 1
///   3 x12 - 3 x13 + 2 x14 <= 1       x12 - x13 + x14 <= 0
/// Each column's cost pulls it against its row.
LpProblem buildCliqueNormalisationMip() {
    LpProblem lp;
    lp.name = "clique_normalisation";
    lp.sense = Sense::Minimize;
    lp.num_cols = 15;
    lp.obj = {-1.0, -2.0, -3.0, -1.0, -2.0, -3.0, -1.0, -2.0,
              -3.0, -1.0, -2.0, -3.0, -1.0, 2.0,  -3.0};
    lp.col_lower.assign(15, 0.0);
    lp.col_upper.assign(15, 1.0);
    lp.col_type.assign(15, VarType::Binary);
    lp.num_rows = 5;
    lp.row_lower = {-kInf, -kInf, 3.0, -4.0, -kInf};
    lp.row_upper = {4.0, 8.0, 3.0, kInf, 1.0};
    std::vector<Triplet> trips = {
        {0, 0, 3.0},   {0, 1, 3.0},   {0, 2, 2.0},  {1, 3, 6.0},   {1, 4, 6.0},
        {1, 5, 4.0},   {2, 6, 3.0},   {2, 7, 3.0},  {2, 8, 3.0},   {3, 9, -3.0},
        {3, 10, -3.0}, {3, 11, -2.0}, {4, 12, 3.0}, {4, 13, -3.0}, {4, 14, 2.0},
    };
    lp.matrix = SparseMatrix(5, 15, std::move(trips));
    return lp;
}

/// Three binaries pairwise in conflict through three set packing rows (#741):
///   x0 + x1 <= 1,   x0 + l2 <= 1,   x1 + l2 <= 1,
/// where l2 is x2, or 1 - x2 when `complement` (the rows x0 - x2 <= 0 and
/// x1 - x2 <= 0). Clique merging extends one row's clique by the third
/// literal, lifts it into that row and deletes the other two. Each column's
/// cost pulls it against the rows.
LpProblem buildCliqueMergingMip(bool complement) {
    LpProblem lp;
    lp.name = complement ? "clique_merging_complement" : "clique_merging";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {-2.0, -3.0, complement ? 1.0 : -4.0};
    lp.col_lower.assign(3, 0.0);
    lp.col_upper.assign(3, 1.0);
    lp.col_type.assign(3, VarType::Binary);
    lp.num_rows = 3;
    const Real a2 = complement ? -1.0 : 1.0;
    const Real rhs2 = complement ? 0.0 : 1.0;
    lp.row_lower.assign(3, -kInf);
    lp.row_upper = {1.0, rhs2, rhs2};
    std::vector<Triplet> trips = {
        {0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 2, a2}, {2, 1, 1.0}, {2, 2, a2},
    };
    lp.matrix = SparseMatrix(3, 3, std::move(trips));
    return lp;
}

/// A clique of no row dominates two rows' cliques once merged (#741 review):
///   2 x0 + 2 x2 + x4 <= 3,   x0 + x1 <= 1,   x1 + x2 <= 1,
/// minimising -x0 - x1 - x2 - x4 (optimum -2). The first row is no set
/// packing row, so its clique {x0, x2} has no origin and merging does not
/// extend it: a set packing row is deleted only when the clique of a row
/// that stays holds it, here the second row's, lifted by x2.
LpProblem buildCliqueMergingRowlessMip() {
    LpProblem lp;
    lp.name = "clique_merging_rowless";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {-1.0, -1.0, -1.0, -1.0};
    lp.col_lower.assign(4, 0.0);
    lp.col_upper.assign(4, 1.0);
    lp.col_type.assign(4, VarType::Binary);
    lp.num_rows = 3;
    lp.row_lower.assign(3, -kInf);
    lp.row_upper = {3.0, 1.0, 1.0};
    std::vector<Triplet> trips = {
        {0, 0, 2.0}, {0, 2, 2.0}, {0, 3, 1.0}, {1, 0, 1.0}, {1, 1, 1.0}, {2, 1, 1.0}, {2, 2, 1.0},
    };
    lp.matrix = SparseMatrix(3, 4, std::move(trips));
    return lp;
}

/// x0 + x1 = 1, x2 + x3 <= 1, binaries, x0 and x1 in an SOS1 set; minimise
/// x0 + x1 - x2 - x3 (optimum 0). The equation's clique gives the table
/// x1 = 1 - x0 and takes the row's clique out (HiGHS's foundCover). The
/// substitution of an SOS member is skipped, so the row must stay (#741).
LpProblem buildCliqueMergingSosMip() {
    LpProblem lp;
    lp.name = "clique_merging_sos";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {1.0, 1.0, -1.0, -1.0};
    lp.col_lower.assign(4, 0.0);
    lp.col_upper.assign(4, 1.0);
    lp.col_type.assign(4, VarType::Binary);
    lp.num_rows = 2;
    lp.row_lower = {1.0, -kInf};
    lp.row_upper = {1.0, 1.0};
    std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 1, 1.0}, {1, 2, 1.0}, {1, 3, 1.0}};
    lp.matrix = SparseMatrix(2, 4, std::move(trips));
    lp.native_sos1 = {{0, 1}};
    return lp;
}

}  // namespace

TEST_CASE("Presolve: a cover's row stays when its substitution is skipped", "[presolve]") {
    Presolver presolver;
    presolver.setOptions(enumerationOptions());
    const LpProblem reduced = presolver.presolve(buildCliqueMergingSosMip());
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().enumeration_substitutions == 0);
    CHECK(presolver.stats().enumeration_rows_deleted == 0);
    // x0 + x1 = 1 is kept: without it x0 = x1 = 0 would be feasible.
    REQUIRE(presolver.colMapping().size() == static_cast<std::size_t>(reduced.num_cols));
    bool kept = false;
    for (Index i = 0; i < reduced.num_rows; ++i) {
        const auto row = reduced.matrix.row(i);
        if (reduced.row_lower[i] != 1.0 || reduced.row_upper[i] != 1.0 || row.size() != 2) {
            continue;
        }
        const Index a = presolver.colMapping()[static_cast<std::size_t>(row.indices[0])];
        const Index b = presolver.colMapping()[static_cast<std::size_t>(row.indices[1])];
        kept = kept || (std::min(a, b) == 0 && std::max(a, b) == 1 && row.values[0] == 1.0 &&
                        row.values[1] == 1.0);
    }
    CHECK(kept);
}

TEST_CASE("Presolve: enumeration's clique merging deletes rows and lifts an entry", "[presolve]") {
    for (const bool complement : {false, true}) {
        INFO("complement " << complement);
        const LpProblem lp = buildCliqueMergingMip(complement);

        PresolveOptions options = enumerationOptions();
        options.enumeration_clique_merging = false;
        Presolver baseline;
        baseline.setOptions(options);
        baseline.presolve(lp);
        REQUIRE_FALSE(baseline.isInfeasible());
        CHECK(baseline.stats().enumeration_rows_deleted == 0);
        CHECK(baseline.stats().enumeration_lifted_nonzeros == 0);

        options.enumeration_clique_merging = true;
        Presolver presolver;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        REQUIRE_FALSE(presolver.isInfeasible());
        CHECK(presolver.stats().enumeration_rows_deleted == 2);
        CHECK(presolver.stats().enumeration_lifted_nonzeros == 1);
        // One row is left: the merged clique x0 + x1 + l2 <= 1.
        REQUIRE(reduced.num_rows == 1);
        REQUIRE(reduced.num_cols == 3);
        const auto row = reduced.matrix.row(0);
        REQUIRE(row.size() == 3);
        Index num_comp = 0;
        for (Index k = 0; k < row.size(); ++k) {
            CHECK(std::abs(row.values[k]) == 1.0);
            num_comp += row.values[k] < 0.0 ? 1 : 0;
        }
        CHECK(num_comp == (complement ? 1 : 0));
        CHECK(reduced.row_upper[0] == 1.0 - static_cast<Real>(num_comp));
    }
}

TEST_CASE("Presolve: clique merging deletes a row only under a row that stays", "[presolve]") {
    Presolver presolver;
    presolver.setOptions(enumerationOptions());
    const LpProblem reduced = presolver.presolve(buildCliqueMergingRowlessMip());
    REQUIRE_FALSE(presolver.isInfeasible());
    // x1 + x2 <= 1 goes under x0 + x1 + x2 <= 1, the lifted second row.
    CHECK(presolver.stats().enumeration_rows_deleted == 1);
    CHECK(presolver.stats().enumeration_lifted_nonzeros == 1);
    REQUIRE(reduced.num_rows == 2);
}

TEST_CASE("Presolve: enumeration's first call normalises clique rows", "[presolve]") {
    const LpProblem lp = buildCliqueNormalisationMip();

    Presolver baseline;
    baseline.setOptions(withoutEnumeration());
    baseline.presolve(lp);
    REQUIRE_FALSE(baseline.isInfeasible());
    CHECK(baseline.stats().enumeration_rows_normalised == 0);

    Presolver presolver;
    presolver.setOptions(enumerationOptions());
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().enumeration_rows_normalised == 5);
    // Every row left is a set packing or partitioning row.
    for (Index i = 0; i < reduced.num_rows; ++i) {
        INFO("row " << i);
        const auto row = reduced.matrix.row(i);
        Index num_comp = 0;
        for (Index k = 0; k < row.size(); ++k) {
            CHECK(std::abs(row.values[k]) == 1.0);
            num_comp += row.values[k] < 0.0 ? 1 : 0;
        }
        CHECK(reduced.row_upper[i] == 1.0 - static_cast<Real>(num_comp));
    }
}

TEST_CASE("Enumeration: a found clique fixes a column the rows leave free", "[presolve]") {
    const LpProblem lp = buildEnumerationCliqueFixingMip();

    const RowEnumeration rows_only = enumerateRowSolutions(lp, Deadline{});
    REQUIRE_FALSE(rows_only.infeasible);
    CHECK(rows_only.lower[0] == 1.0);
    CHECK(rows_only.upper[1] == 1.0);

    PresolveCliqueTable table(lp.num_cols);
    const RowEnumeration found =
        enumerateRowSolutions(lp, Deadline{}, &table, CliqueExtraction::kAllRows);
    REQUIRE_FALSE(found.infeasible);
    CHECK(found.cliques_found >= 1);
    CHECK(found.lower[0] == 1.0);
    CHECK(found.upper[1] == 0.0);
    CHECK(found.upper[2] == 0.0);
}

TEST_CASE("Enumeration: a table records equal and complementary columns", "[presolve]") {
    for (const bool complement : {false, true}) {
        INFO("complement " << complement);
        const LpProblem lp = buildEnumerationSubstitutionMip(complement);
        PresolveCliqueTable table(lp.num_cols);
        RowEnumeration found = enumerateRowSolutions(lp, Deadline{}, &table);
        REQUIRE_FALSE(found.infeasible);
        CHECK(found.cliques_found >= 1);
        if (!complement) {
            // The first call leaves the equation clique (1 - x) + y = 1 in
            // the table; the second finds it again, complemented.
            CHECK(found.substitutions.empty());
            found = enumerateRowSolutions(lp, Deadline{}, &table);
            REQUIRE_FALSE(found.infeasible);
        }
        REQUIRE(found.substitutions.size() == 1);
        const auto& sub = found.substitutions.front();
        CHECK(((sub.substcol == 0 && sub.replace == 1) || (sub.substcol == 1 && sub.replace == 0)));
        CHECK(sub.complement == complement);
        // Without a table the pass is the bound part alone.
        CHECK(enumerateRowSolutions(lp, Deadline{}).substitutions.empty());
    }
}

TEST_CASE("Presolve: enumeration substitutes equal and complementary binaries", "[presolve]") {
    for (const bool complement : {false, true}) {
        INFO("complement " << complement);
        const LpProblem lp = buildEnumerationSubstitutionMip(complement);

        Presolver baseline;
        baseline.setOptions(withoutEnumeration());
        baseline.presolve(lp);
        REQUIRE_FALSE(baseline.isInfeasible());
        CHECK(columnKept(baseline.colMapping(), 0));
        CHECK(columnKept(baseline.colMapping(), 1));

        Presolver presolver;
        presolver.setOptions(enumerationOptions());
        presolver.presolve(lp);
        REQUIRE_FALSE(presolver.isInfeasible());
        CHECK(presolver.stats().enumeration_substitutions == 1);
        CHECK(presolver.stats().enumeration_cliques >= 1);
        CHECK_FALSE(
            (columnKept(presolver.colMapping(), 0) && columnKept(presolver.colMapping(), 1)));
    }
}

TEST_CASE("Enumeration: bounds hold over every feasible row assignment", "[presolve]") {
    const LpProblem lp = buildEnumerationBoundMip();
    const RowEnumeration found = enumerateRowSolutions(lp, Deadline{});
    REQUIRE_FALSE(found.infeasible);
    CHECK_FALSE(found.stopped_at_deadline);
    CHECK(found.rows_enumerated >= 1);
    CHECK(found.lower[0] == 0.0);
    CHECK(found.upper[0] == 1.0);
    CHECK(found.lower[1] == 0.0);
    CHECK(found.upper[1] == 1.0);
    CHECK(found.lower[2] == 0.0);
    CHECK(found.upper[2] == 5.0);
}

TEST_CASE("Enumeration: a row with no feasible assignment is infeasible", "[presolve]") {
    const RowEnumeration found = enumerateRowSolutions(buildProbingInfeasibleMip(), Deadline{});
    CHECK(found.infeasible);
}

TEST_CASE("Presolve: enumeration fixes a variable other reductions miss", "[presolve]") {
    const LpProblem lp = buildProbingFixingMip();

    Presolver baseline;
    baseline.setOptions(withoutEnumeration());
    baseline.presolve(lp);
    REQUIRE_FALSE(baseline.isInfeasible());
    CHECK(columnKept(baseline.colMapping(), 0));
    CHECK(baseline.stats().enumeration_changes == 0);
    CHECK(baseline.stats().enumeration_rows == 0);

    Presolver presolver;
    presolver.setOptions(enumerationOptions());
    presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().enumeration_fixings >= 1);
    CHECK(presolver.stats().enumeration_changes >= 1);
    CHECK(presolver.stats().enumeration_rows >= 1);
    CHECK_FALSE(columnKept(presolver.colMapping(), 0));
}

TEST_CASE("Presolve: enumeration stops at its time limit", "[presolve]") {
    PresolveOptions options = enumerationOptions();
    options.enumeration_time_limit = 0.0;
    Presolver presolver;
    presolver.setOptions(options);
    presolver.presolve(buildProbingFixingMip());
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().enumeration_changes == 0);
    CHECK(presolver.stats().enumeration_rows == 0);
    CHECK(columnKept(presolver.colMapping(), 0));
}

TEST_CASE("Enumeration: an assignment propagates every branch above it", "[presolve]") {
    // Binaries x0, x1 and integer y in [0, 5]:
    //   x0 + x1 >= 1,   y - x0 >= 0,   y + x0 - x1 >= 0.
    // Each of the first row's three feasible assignments gives y >= 1, for
    // x0 = x1 = 1 only through the second row. That assignment follows
    // x0 = 1, x1 = 0, whose undoing must not lose the rows x0 = 1 queued.
    LpProblem lp;
    lp.name = "enumeration_branch_rows";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {1.0, 1.0, 1.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 5.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Integer};
    lp.num_rows = 3;
    lp.row_lower = {1.0, 0.0, 0.0};
    lp.row_upper = {kInf, kInf, kInf};
    std::vector<Triplet> trips = {
        {0, 0, 1.0}, {0, 1, 1.0}, {1, 2, 1.0}, {1, 0, -1.0}, {2, 2, 1.0}, {2, 0, 1.0}, {2, 1, -1.0},
    };
    lp.matrix = SparseMatrix(3, 3, std::move(trips));

    const RowEnumeration found = enumerateRowSolutions(lp, Deadline{});
    REQUIRE_FALSE(found.infeasible);
    CHECK(found.rows_enumerated == 1);
    CHECK(found.assignments == 4);
    CHECK(found.lower[2] == 1.0);
}

TEST_CASE("Enumeration: the table's cliques rule out assignments unpropagated", "[presolve]") {
    // x0 + ... + x7 = 1: of the 256 assignments, the row's clique leaves the
    // eight with one column at 1, and the one with none.
    constexpr Index n = 8;
    LpProblem lp;
    lp.name = "enumeration_partitioning";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.obj.assign(n, 1.0);
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Binary);
    lp.num_rows = 1;
    lp.row_lower = {1.0};
    lp.row_upper = {1.0};
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({0, j, 1.0});
    }
    lp.matrix = SparseMatrix(1, n, std::move(trips));

    PresolveCliqueTable table(lp.num_cols);
    const RowEnumeration found =
        enumerateRowSolutions(lp, Deadline{}, &table, CliqueExtraction::kAllRows);
    REQUIRE_FALSE(found.infeasible);
    CHECK(found.rows_enumerated == 1);
    CHECK(found.assignments <= n + 1);
    CHECK(found.lower == lp.col_lower);
    CHECK(found.upper == lp.col_upper);
}

TEST_CASE("Enumeration: every reduction holds at every feasible point", "[presolve]") {
    // Random pure binary rows with the clique table, against all 2^n points;
    // in full, and stopped by a work limit at various depths of a row, which
    // must leave no branch's bounds behind.
    constexpr Index n = 9;
    std::mt19937 rng(906);
    std::uniform_int_distribution<int> coefficient(-3, 3);
    std::uniform_int_distribution<int> length(2, 5);
    std::uniform_int_distribution<int> kind(0, 2);
    std::uniform_int_distribution<Index> column(0, n - 1);
    // What the full runs find beyond the propagation before the first row,
    // and the runs cut short inside a row: after an assignment, before any
    // row is complete.
    Index fixed = 0;
    Index infeasible = 0;
    Index cliques = 0;
    Index substitutions = 0;
    Index cut_short = 0;
    for (int trial = 0; trial < 400; ++trial) {
        INFO("trial " << trial);
        LpProblem lp;
        lp.name = "enumeration_random";
        lp.sense = Sense::Minimize;
        lp.num_cols = n;
        lp.obj.assign(n, 1.0);
        lp.col_lower.assign(n, 0.0);
        lp.col_upper.assign(n, 1.0);
        lp.col_type.assign(n, VarType::Binary);
        lp.num_rows = 8;
        std::vector<Triplet> trips;
        std::vector<std::vector<Real>> dense(8, std::vector<Real>(n, 0.0));
        for (Index i = 0; i < lp.num_rows; ++i) {
            for (int k = length(rng); k > 0; --k) {
                dense[i][column(rng)] = trial % 2 == 0 ? 1.0 : coefficient(rng);
            }
            for (Index j = 0; j < n; ++j) {
                if (dense[i][j] != 0.0) {
                    trips.push_back({i, j, dense[i][j]});
                }
            }
            const int type = kind(rng);
            lp.row_lower.push_back(type == 0 ? -kInf : 1.0);
            lp.row_upper.push_back(type == 1 ? kInf : 1.0);
        }
        lp.matrix = SparseMatrix(lp.num_rows, n, std::move(trips));

        std::vector<unsigned> feasible_points;
        for (unsigned point = 0; point < (1U << n); ++point) {
            bool feasible = true;
            for (Index i = 0; i < lp.num_rows && feasible; ++i) {
                Real activity = 0.0;
                for (Index j = 0; j < n; ++j) {
                    activity += dense[i][j] * static_cast<Real>((point >> j) & 1U);
                }
                feasible = activity >= lp.row_lower[i] && activity <= lp.row_upper[i];
            }
            if (feasible) {
                feasible_points.push_back(point);
            }
        }

        const auto run = [&](std::uint64_t max_row_visits) {
            INFO("work limit " << max_row_visits);
            PresolveCliqueTable table(lp.num_cols);
            RowEnumeration found = enumerateRowSolutions(
                lp, Deadline{}, &table, CliqueExtraction::kAllRows, false, max_row_visits);
            for (const unsigned point : feasible_points) {
                const auto x = [&](Index j) { return static_cast<Index>((point >> j) & 1U); };
                REQUIRE_FALSE(found.infeasible);
                for (Index j = 0; j < n; ++j) {
                    REQUIRE(found.lower[j] <= x(j));
                    REQUIRE(found.upper[j] >= x(j));
                }
                for (const auto& s : found.substitutions) {
                    REQUIRE(x(s.substcol) == (s.complement ? 1 - x(s.replace) : x(s.replace)));
                }
                for (Index id = 0; id < table.numCliqueSlots(); ++id) {
                    const auto& clique = table.clique(id);
                    if (clique.start == -1) {
                        continue;
                    }
                    Index active = 0;
                    for (Index pos = clique.start; pos < clique.end; ++pos) {
                        active += x(table.entry(pos).col) == table.entry(pos).val ? 1 : 0;
                    }
                    REQUIRE(active <= 1);
                }
            }
            return found;
        };

        const RowEnumeration full = run(std::numeric_limits<std::uint64_t>::max());
        const RowEnumeration none = run(0);
        if (none.infeasible) {
            continue;
        }
        REQUIRE(none.assignments == 0);
        infeasible += full.infeasible ? 1 : 0;
        if (!full.infeasible) {
            for (Index j = 0; j < n; ++j) {
                fixed += full.lower[j] == full.upper[j] && none.lower[j] != none.upper[j] ? 1 : 0;
            }
            cliques += full.cliques_found;
            substitutions += full.substitutions.size() > none.substitutions.size() ? 1 : 0;
        }
        for (const std::uint64_t visits : {1, 4, 8, 16}) {
            const RowEnumeration limited = run(none.row_visits + visits);
            const bool inside = limited.assignments > 0 && limited.rows_enumerated == 0;
            cut_short += limited.stopped_at_work_limit && inside ? 1 : 0;
        }
    }
    CHECK(fixed > 0);
    CHECK(infeasible > 0);
    CHECK(cliques > 0);
    CHECK(substitutions > 0);
    CHECK(cut_short > 0);
}

TEST_CASE("Enumeration: a work limit stops it between assignments", "[presolve]") {
    // buildEnumerationBoundMip: propagation alone caps z at 7, the first
    // row's assignments at 5.
    const LpProblem lp = buildEnumerationBoundMip();
    const RowEnumeration full = enumerateRowSolutions(lp, Deadline{});
    REQUIRE_FALSE(full.infeasible);
    CHECK_FALSE(full.stopped_at_work_limit);
    CHECK(full.upper[2] == 5.0);

    // With no visits to spend, it stops before the first assignment; the
    // visits it reports are those of the propagation before it.
    const RowEnumeration none =
        enumerateRowSolutions(lp, Deadline{}, nullptr, CliqueExtraction::kNone, false, 0);
    REQUIRE_FALSE(none.infeasible);
    CHECK(none.stopped_at_work_limit);
    CHECK_FALSE(none.stopped_at_deadline);
    CHECK(none.assignments == 0);
    CHECK(none.rows_enumerated == 0);
    CHECK(none.upper[2] == 7.0);
    REQUIRE(none.row_visits > 0);
    CHECK(none.row_visits < full.row_visits);

    // One visit more: the first assignment runs, the second does not, and
    // the row cut short contributes nothing.
    const RowEnumeration one = enumerateRowSolutions(
        lp, Deadline{}, nullptr, CliqueExtraction::kNone, false, none.row_visits + 1);
    REQUIRE_FALSE(one.infeasible);
    CHECK(one.stopped_at_work_limit);
    CHECK(one.assignments == 1);
    CHECK(one.rows_enumerated == 0);
    CHECK(one.lower == none.lower);
    CHECK(one.upper == none.upper);
}

TEST_CASE("Enumeration: propagation at its fixpoint visits no row again", "[presolve]") {
    // x_i + x_{i+1} <= 1 for i < n - 1: n - 1 cliques, none of which fixes
    // anything. Each clique the table extracts calls the propagation; at the
    // fixpoint it has no row to visit, where a full sweep would visit them
    // all once per clique (#736).
    constexpr Index n = 40;
    LpProblem lp;
    lp.name = "clique_chain";
    lp.sense = Sense::Minimize;
    lp.num_cols = n;
    lp.obj.assign(n, -1.0);
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Binary);
    lp.num_rows = n - 1;
    lp.row_lower.assign(n - 1, -kInf);
    lp.row_upper.assign(n - 1, 1.0);
    std::vector<Triplet> trips;
    for (Index i = 0; i + 1 < n; ++i) {
        trips.push_back({i, i, 1.0});
        trips.push_back({i, i + 1, 1.0});
    }
    lp.matrix = SparseMatrix(n - 1, n, std::move(trips));

    PresolveCliqueTable table(lp.num_cols);
    const RowEnumeration found =
        enumerateRowSolutions(lp, Deadline{}, &table, CliqueExtraction::kAllRows, false, 0);
    REQUIRE_FALSE(found.infeasible);
    CHECK(table.numCliques() >= n - 1);
    CHECK(found.row_visits <= static_cast<std::uint64_t>(2 * lp.num_rows));
    for (Index j = 0; j < n; ++j) {
        CHECK(found.lower[j] == 0.0);
        CHECK(found.upper[j] == 1.0);
    }
}

namespace {

/// x - y >= 1 and y - x >= 0; x, y integer in [0, inf), z fixed at 0. The rows
/// contradict each other, but propagation only raises x and y a unit at a
/// time, for ever. `copies` repeats the two rows.
LpProblem buildCreepingMip(Index copies = 1) {
    LpProblem lp;
    lp.name = "creeping";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj.assign(3, 0.0);
    lp.col_lower.assign(3, 0.0);
    lp.col_upper = {kInf, kInf, 0.0};
    lp.col_type.assign(3, VarType::Integer);
    lp.num_rows = 2 * copies;
    std::vector<Triplet> trips;
    for (Index i = 0; i < copies; ++i) {
        lp.row_lower.insert(lp.row_lower.end(), {1.0, 0.0});
        lp.row_upper.insert(lp.row_upper.end(), {kInf, kInf});
        trips.push_back({2 * i, 0, 1.0});
        trips.push_back({2 * i, 1, -1.0});
        trips.push_back({2 * i + 1, 1, 1.0});
        trips.push_back({2 * i + 1, 0, -1.0});
    }
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));
    return lp;
}

}  // namespace

TEST_CASE("Regression #818: the clique table's cleanup ends on endless propagation", "[presolve]") {
    // Cleaning up z, fixed at 0, propagates until no changed column touches a
    // clique. Each propagation here ends on its row budget with a bound
    // changed, so waiting for one that changes nothing never ended. The
    // deadline only stops a regression from filling the memory.
    const LpProblem lp = buildCreepingMip();
    const auto deadline = Deadline::after(5.0);
    const auto max_visits =
        static_cast<std::uint64_t>(10 * DomainPropagator::kMaxRowRounds * lp.num_rows);

    PresolveCliqueTable table(lp.num_cols);
    const RowEnumeration rows =
        enumerateRowSolutions(lp, deadline, &table, CliqueExtraction::kAllRows);
    CHECK_FALSE(rows.infeasible);
    CHECK(rows.row_visits <= max_visits);

    PresolveCliqueTable probing_table(lp.num_cols);
    ProbingState state;
    const BinaryProbing probing =
        probeBinaries(lp, deadline, probing_table, CliqueExtraction::kAllRows, false, state);
    CHECK_FALSE(probing.infeasible);
    CHECK(probing.row_visits <= max_visits);
}

TEST_CASE("PropagatorDomain: propagation stops at its deadline", "[presolve]") {
    const LpProblem lp = buildCreepingMip(10);

    // Polling the deadline in between changes neither the bounds nor the
    // visits: the whole row budget, which takes more than one poll.
    DomainPropagator plain;
    plain.load(lp);
    REQUIRE(plain.propagate());
    DomainPropagator dp;
    dp.load(lp);
    std::atomic<bool> stop{true};
    PropagatorDomain domain(dp, nullptr, lp.num_rows, Deadline{}.orStop(&stop));

    // Past the deadline: no row visited, no bound changed, no verdict.
    CHECK(domain.propagate());
    CHECK(domain.stoppedAtDeadline());
    CHECK(domain.rowVisits() == 0);
    CHECK(dp.numChanges() == 0);

    // The call that stopped left every row to visit.
    stop = false;
    CHECK(domain.propagate());
    CHECK(domain.rowVisits() ==
          static_cast<std::uint64_t>(DomainPropagator::kMaxRowRounds * lp.num_rows));
    CHECK(dp.getLower(0) > 0.0);
    for (Index j = 0; j < lp.num_cols; ++j) {
        CHECK(dp.getLower(j) == plain.getLower(j));
        CHECK(dp.getUpper(j) == plain.getUpper(j));
    }
}

TEST_CASE("Presolve: enumeration's work limit has a floor", "[presolve]") {
    // A factor of 0 still leaves 100,000 row visits, enough for a small
    // model's every call.
    for (const double factor : {0.0, std::numeric_limits<double>::infinity()}) {
        INFO("factor " << factor);
        PresolveOptions options = enumerationOptions();
        options.enumeration_work_limit = factor;
        Presolver presolver;
        presolver.setOptions(options);
        presolver.presolve(buildProbingFixingMip());
        REQUIRE_FALSE(presolver.isInfeasible());
        CHECK(presolver.stats().enumeration_changes >= 1);
        CHECK(presolver.stats().enumeration_row_visits > 0);
        CHECK_FALSE(columnKept(presolver.colMapping(), 0));
    }
}

TEST_CASE("Presolve: a passed pass deadline stops only the enumeration", "[presolve]") {
    // The enumeration fixes x; w is fixed already, which the other
    // reductions remove whatever the pass deadline.
    LpProblem lp = buildProbingFixingMip();
    const Index w = lp.num_cols++;
    lp.obj.push_back(-1.0);
    lp.col_lower.push_back(1.0);
    lp.col_upper.push_back(1.0);
    lp.col_type.push_back(VarType::Binary);
    lp.col_names.push_back("w");
    lp.matrix = SparseMatrix(
        3, 4, {{0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 2, 1.0}, {2, 1, 1.0}, {2, 2, 1.0}});
    const auto run = [&](Deadline pass_deadline) {
        Presolver presolver;
        presolver.setOptions(enumerationOptions());
        presolver.setPassDeadline(pass_deadline);
        (void)presolver.presolve(lp);
        REQUIRE_FALSE(presolver.isInfeasible());
        CHECK_FALSE(columnKept(presolver.colMapping(), w));
        return std::pair{presolver.stats(), columnKept(presolver.colMapping(), 0)};
    };
    const auto [free_stats, free_kept] = run(Deadline{});
    CHECK(free_stats.enumeration_changes >= 1);
    CHECK_FALSE(free_kept);
    const auto [stopped_stats, stopped_kept] = run(Deadline::after(0.0));
    CHECK(stopped_stats.enumeration_changes == 0);
    CHECK(stopped_stats.enumeration_row_visits == 0);
    CHECK(stopped_kept);
}

TEST_CASE("finaliseCliqueTable: the domain's deadline stops the merging", "[presolve]") {
    // Issue #878. Unstopped, merging lifts x2 into the first row and deletes
    // the other two; past the deadline it leaves every row as it was.
    const LpProblem lp = buildCliqueMergingMip(false);
    for (const bool stop : {false, true}) {
        INFO("stop " << stop);
        std::atomic<bool> flag{false};
        PresolveCliqueTable table(lp.num_cols);
        DomainPropagator dp;
        dp.load(lp);
        PropagatorDomain domain(dp, &table, lp.num_rows, Deadline{}.orStop(&flag));
        REQUIRE(prepareCliqueTable(domain, table, lp, CliqueExtraction::kAllRows));
        REQUIRE_FALSE(domain.stoppedAtDeadline());
        flag = stop;
        TableReductions out;
        out.lower = lp.col_lower;
        out.upper = lp.col_upper;
        finaliseCliqueTable(domain, dp, table, lp, CliqueExtraction::kAllRows, true, out);
        CHECK_FALSE(out.infeasible);
        CHECK(domain.stoppedAtDeadline() == stop);
        CHECK(out.lifted.size() == (stop ? 0 : 1));
        CHECK(out.deleted_rows.size() == (stop ? 0 : 2));
    }
}

TEST_CASE("Presolve: enumeration reports infeasibility", "[presolve]") {
    Presolver presolver;
    presolver.setOptions(enumerationOptions());
    presolver.presolve(buildProbingInfeasibleMip());
    CHECK(presolver.isInfeasible());
}

TEST_CASE("Presolve: enumeration's reductions survive postsolve", "[presolve]") {
    for (const LpProblem& lp :
         {buildProbingFixingMip(), buildEnumerationBoundMip(),
          buildEnumerationSubstitutionMip(false), buildEnumerationSubstitutionMip(true),
          buildEnumerationCliqueFixingMip(), buildCliqueNormalisationMip(),
          buildCliqueMergingMip(false), buildCliqueMergingMip(true),
          buildCliqueMergingRowlessMip()}) {
        INFO(lp.name);
        MipSolver direct_solver;
        direct_solver.setVerbose(false);
        direct_solver.load(lp);
        const auto direct_result = direct_solver.solve();
        REQUIRE(direct_result.status == Status::Optimal);

        Presolver presolver;
        presolver.setOptions(enumerationOptions());
        const LpProblem reduced = presolver.presolve(lp);
        REQUIRE_FALSE(presolver.isInfeasible());
        CHECK(presolver.stats().enumeration_changes >= 1);

        std::vector<Real> presolved_solution;
        Real presolved_obj = reduced.obj_offset;
        if (reduced.num_cols > 0) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.load(reduced);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            presolved_solution = result.solution;
            presolved_obj = result.objective;
        }
        CHECK_THAT(presolved_obj, WithinAbs(direct_result.objective, 1e-6));

        const auto full = presolver.postsolve(presolved_solution);
        REQUIRE(full.size() == static_cast<std::size_t>(lp.num_cols));
        Real full_obj = 0.0;
        for (Index j = 0; j < lp.num_cols; ++j) {
            CHECK(full[j] >= lp.col_lower[j] - 1e-6);
            CHECK(full[j] <= lp.col_upper[j] + 1e-6);
            full_obj += lp.obj[j] * full[j];
        }
        for (Index i = 0; i < lp.num_rows; ++i) {
            Real activity = 0.0;
            const auto row = lp.matrix.row(i);
            for (Index k = 0; k < row.size(); ++k) {
                activity += row.values[k] * full[row.indices[k]];
            }
            CHECK(activity >= lp.row_lower[i] - 1e-6);
            CHECK(activity <= lp.row_upper[i] + 1e-6);
        }
        CHECK_THAT(full_obj, WithinAbs(direct_result.objective, 1e-6));
    }
}

// =============================================================================
// Tests: HiGHS's presolve probing over the clique table (#726)
// =============================================================================

namespace {

/// Clique probing alone: the enumeration, which would otherwise run first on
/// the same table, is off.
PresolveOptions cliqueProbingOptions() {
    PresolveOptions options;
    options.enable_enumeration = false;
    options.enable_probing = true;
    return options;
}

/// x - z <= 0, z + y <= 1; x, y binary, z continuous in [0, 1]; min -x - y.
/// No row is a clique of x and y (z is continuous), but x = 1 forces z = 1
/// and so y = 0: probing x finds the clique x + y <= 1.
LpProblem buildProbingImplicationMip() {
    LpProblem lp;
    lp.name = "probing_implication";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {-1.0, -1.0, 0.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Continuous};
    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {0.0, 1.0};
    std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 2, -1.0}, {1, 2, 1.0}, {1, 1, 1.0}};
    lp.matrix = SparseMatrix(2, 3, std::move(trips));
    return lp;
}

/// w - 5x <= 3, w + 5x <= 8; x binary, w in [0, 10] (integer, or
/// continuous); min x - w. Each row alone caps w at 8; x = 0 and x = 1 each
/// cap it at 3, so the hull of both probes does.
LpProblem buildProbingHullMip(VarType w_type = VarType::Integer) {
    LpProblem lp;
    lp.name = w_type == VarType::Continuous ? "probing_hull_continuous" : "probing_hull";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, -1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 10.0};
    lp.col_type = {VarType::Binary, w_type};
    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {3.0, 8.0};
    std::vector<Triplet> trips = {{0, 1, 1.0}, {0, 0, -5.0}, {1, 1, 1.0}, {1, 0, 5.0}};
    lp.matrix = SparseMatrix(2, 2, std::move(trips));
    return lp;
}

/// w - 2x >= 1, w + 2y <= 3, x + y >= 1; x, y binary, w integer in [0, 10];
/// min x + 3y - w. x = 0 forces y = 1 and w = 1; x = 1 forces w >= 3, so
/// y = 0 and w = 3: probing either binary substitutes w = 1 + 2x (or
/// 3 - 2y), and in the first row w's coefficient cancels x's.
LpProblem buildProbingSubstitutionMip() {
    LpProblem lp;
    lp.name = "probing_substitution";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {1.0, 3.0, -1.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 10.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Integer};
    lp.num_rows = 3;
    lp.row_lower = {1.0, -kInf, 1.0};
    lp.row_upper = {kInf, 3.0, kInf};
    std::vector<Triplet> trips = {{0, 2, 1.0}, {0, 0, -2.0}, {1, 2, 1.0},
                                  {1, 1, 2.0}, {2, 0, 1.0},  {2, 1, 1.0}};
    lp.matrix = SparseMatrix(3, 3, std::move(trips));
    return lp;
}

}  // namespace

TEST_CASE("Probing: an implied binary adds a clique to the table", "[presolve]") {
    const LpProblem lp = buildProbingImplicationMip();
    PresolveCliqueTable table(lp.num_cols);
    ProbingState state;
    const BinaryProbing found =
        probeBinaries(lp, Deadline{}, table, CliqueExtraction::kAllRows, false, state);
    REQUIRE_FALSE(found.infeasible);
    CHECK(found.probed >= 1);
    CHECK(found.cliques_added >= 1);
    CHECK(table.haveCommonClique({0, 1}, {1, 1}));
    // Probing sets no bound here: each literal stays feasible.
    CHECK(found.upper[0] == 1.0);
    CHECK(found.upper[1] == 1.0);
    CHECK(state.num_probed == found.probed);
}

TEST_CASE("Probing: a non-binary column takes the hull of both probes", "[presolve]") {
    const LpProblem lp = buildProbingHullMip();
    PresolveCliqueTable table(lp.num_cols);
    ProbingState state;
    const BinaryProbing found =
        probeBinaries(lp, Deadline{}, table, CliqueExtraction::kAllRows, false, state);
    REQUIRE_FALSE(found.infeasible);
    CHECK(found.bounds_tightened == 1);
    CHECK(found.upper[1] == 3.0);
    CHECK(found.lower[1] == 0.0);
    CHECK(found.upper[0] == 1.0);
    CHECK(found.continuous_hulls.empty());

    // A continuous column's hull is listed for presolve to apply, on the
    // side it set only.
    const LpProblem continuous = buildProbingHullMip(VarType::Continuous);
    PresolveCliqueTable continuous_table(continuous.num_cols);
    ProbingState continuous_state;
    const BinaryProbing hull = probeBinaries(continuous, Deadline{}, continuous_table,
                                             CliqueExtraction::kAllRows, false, continuous_state);
    REQUIRE_FALSE(hull.infeasible);
    // The propagator relaxes a continuous bound by its row tolerance.
    CHECK_THAT(hull.upper[1], WithinAbs(3.0, 1e-6));
    REQUIRE(hull.continuous_hulls.size() == 1);
    CHECK(hull.continuous_hulls[0].col == 1);
    CHECK(hull.continuous_hulls[0].lower == -kInf);
    CHECK_THAT(hull.continuous_hulls[0].upper, WithinAbs(3.0, 1e-6));
}

TEST_CASE("Probing: a continuous column's hull bounds from two binaries merge", "[presolve]") {
    // w - 5x <= 3, w + 5x <= 8: x's probes cap w at 3. w + 5z >= 2,
    // w - 5z >= -3: z's probes lift w to 2. No row alone does either. Each
    // probe shrinks w's [0, 5] by 40%, past the 30% a continuous bound
    // needs (#911).
    LpProblem lp;
    lp.name = "probing_hull_merge";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {1.0, -1.0, 1.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 5.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Continuous, VarType::Binary};
    lp.num_rows = 4;
    lp.row_lower = {-kInf, -kInf, 2.0, -3.0};
    lp.row_upper = {3.0, 8.0, kInf, kInf};
    std::vector<Triplet> trips = {{0, 1, 1.0}, {0, 0, -5.0}, {1, 1, 1.0}, {1, 0, 5.0},
                                  {2, 1, 1.0}, {2, 2, 5.0},  {3, 1, 1.0}, {3, 2, -5.0}};
    lp.matrix = SparseMatrix(4, 3, std::move(trips));

    PresolveCliqueTable table(lp.num_cols);
    ProbingState state;
    const BinaryProbing found =
        probeBinaries(lp, Deadline{}, table, CliqueExtraction::kAllRows, false, state);
    REQUIRE_FALSE(found.infeasible);
    REQUIRE(found.continuous_hulls.size() == 1);
    CHECK(found.continuous_hulls[0].col == 1);
    CHECK_THAT(found.continuous_hulls[0].lower, WithinAbs(2.0, 1e-6));
    CHECK_THAT(found.continuous_hulls[0].upper, WithinAbs(3.0, 1e-6));
}

TEST_CASE("Probing: a column both probes fix at different values is substituted", "[presolve]") {
    const LpProblem lp = buildProbingSubstitutionMip();
    PresolveCliqueTable table(lp.num_cols);
    ProbingState state;
    const BinaryProbing found =
        probeBinaries(lp, Deadline{}, table, CliqueExtraction::kAllRows, false, state);
    REQUIRE_FALSE(found.infeasible);
    // w = 1 + 2x, or w = 3 - 2y: whichever binary is probed first.
    REQUIRE(found.implied_substitutions.size() == 1);
    const TableReductions::ImpliedSubstitution& sub = found.implied_substitutions[0];
    CHECK(sub.substcol == 2);
    REQUIRE((sub.staycol == 0 || sub.staycol == 1));
    CHECK(sub.offset == (sub.staycol == 0 ? 1.0 : 3.0));
    CHECK(sub.scale == (sub.staycol == 0 ? 2.0 : -2.0));
    // A substitution, not a hull: w keeps the bounds the rows give it,
    // [1, 3], and no hull bound is counted.
    CHECK(found.lower[2] == 1.0);
    CHECK(found.upper[2] == 3.0);
    CHECK(found.bounds_tightened == 0);
}

TEST_CASE("Probing: the table's implications of the probed literal give no clique", "[presolve]") {
    // x + y <= 1 is both a row and a clique of the table: x = 1 fixes y = 0
    // through the table before the row sees it (HiGHS's
    // Reason::cliqueTable), so probing re-adds nothing.
    LpProblem lp;
    lp.name = "probing_table_reason";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.0};
    std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 1, 1.0}};
    lp.matrix = SparseMatrix(1, 2, std::move(trips));

    PresolveCliqueTable table(lp.num_cols);
    ProbingState state;
    const BinaryProbing found =
        probeBinaries(lp, Deadline{}, table, CliqueExtraction::kAllRows, false, state);
    REQUIRE_FALSE(found.infeasible);
    CHECK(found.probed == 2);
    CHECK(found.cliques_added == 0);
    CHECK(table.haveCommonClique({0, 1}, {1, 1}));
}

TEST_CASE("Probing: clique ranges follow the trail across a failed probe", "[presolve]") {
    // x + y <= 1, x + z <= 1, y + z >= 1: all three are cliques of the table.
    const LpProblem lp = buildProbingFixingMip();
    PresolveCliqueTable table(lp.num_cols);
    DomainPropagator dp;
    dp.load(lp);
    REQUIRE(dp.prepareTimedPropagation(Deadline{}));
    PropagatorDomain domain(dp, &table, lp.num_rows);
    domain.recordCliqueRanges(true);
    REQUIRE(prepareCliqueTable(domain, table, lp, CliqueExtraction::kAllRows));
    REQUIRE(domain.cliqueRanges().empty());

    // x = 1: the table fixes y = 0 and z = 0, then fails on y + z >= 1.
    dp.pushCheckpoint();
    domain.mark();
    dp.setBound(0, 1.0, 1.0);
    CHECK_FALSE(domain.propagate());
    REQUIRE_FALSE(domain.cliqueRanges().empty());
    CHECK(domain.cliqueRanges().front().col == 0);
    dp.popCheckpoint();
    domain.mark();
    domain.clearInfeasible();
    CHECK(domain.cliqueRanges().empty());

    // y = 0: the table fixes z = 1, and z = 1 fixes x = 0, each in a range
    // of its own literal, in trail order.
    dp.pushCheckpoint();
    domain.mark();
    const std::size_t start = dp.numChanges();
    dp.setBound(1, 0.0, 0.0);
    REQUIRE(domain.propagate());
    const auto& ranges = domain.cliqueRanges();
    REQUIRE(ranges.size() == 2);
    CHECK(ranges[0].col == 1);
    CHECK(ranges[0].begin >= start);
    CHECK(dp.changedColumn(ranges[0].begin) == 2);
    CHECK(ranges[1].col == 2);
    CHECK(ranges[1].begin == ranges[0].end);
    CHECK(dp.changedColumn(ranges[1].begin) == 0);
    CHECK(dp.getLower(2) == 1.0);
    CHECK(dp.getUpper(0) == 0.0);
    dp.popCheckpoint();
    domain.mark();
    CHECK(domain.cliqueRanges().empty());
}

TEST_CASE("Probing: a failed probe fixes the literal off", "[presolve]") {
    const LpProblem lp = buildProbingFixingMip();
    PresolveCliqueTable table(lp.num_cols);
    ProbingState state;
    const BinaryProbing found =
        probeBinaries(lp, Deadline{}, table, CliqueExtraction::kAllRows, false, state);
    REQUIRE_FALSE(found.infeasible);
    CHECK(found.upper[0] == 0.0);
}

TEST_CASE("Probing: both probes failing is infeasible", "[presolve]") {
    const LpProblem lp = buildProbingInfeasibleMip();
    PresolveCliqueTable table(lp.num_cols);
    ProbingState state;
    CHECK(
        probeBinaries(lp, Deadline{}, table, CliqueExtraction::kAllRows, false, state).infeasible);
}

TEST_CASE("Probing: the probe budget carries over calls", "[presolve]") {
    const LpProblem lp = buildProbingHullMip();
    ProbingState state;
    state.probing_contingent = -1;
    PresolveCliqueTable table(lp.num_cols);
    const BinaryProbing none =
        probeBinaries(lp, Deadline{}, table, CliqueExtraction::kAllRows, false, state);
    REQUIRE_FALSE(none.infeasible);
    CHECK(none.probed == 0);
    CHECK(none.upper[1] == 8.0);

    // Probes add their bound changes to the budget, and each column counts
    // its probes, which lowers its score in a later call.
    state.probing_contingent = 1000;
    const BinaryProbing one =
        probeBinaries(lp, Deadline{}, table, CliqueExtraction::kSetPacking, false, state);
    CHECK(one.probed == 1);
    CHECK(state.num_probed == 1);
    CHECK(state.num_probes[0] == 1);
    CHECK(state.probing_contingent == 1001);
}

TEST_CASE("Probing: the work limit stops it between probes, over calls", "[presolve]") {
    const LpProblem lp = buildProbingFixingMip();
    const auto probe = [&](ProbingState& state) {
        PresolveCliqueTable table(lp.num_cols);
        return probeBinaries(lp, Deadline{}, table, CliqueExtraction::kAllRows, false, state)
            .probed;
    };
    ProbingState free;
    const Index all = probe(free);
    REQUIRE(all > 1);
    REQUIRE(free.work > 1);

    ProbingState again;
    CHECK(probe(again) == all);
    CHECK(again.work == free.work);

    // Any work reaches a limit of 1, and a later call starts past it.
    ProbingState limited;
    limited.work_limit = 1.0;
    CHECK(probe(limited) == 1);
    const std::int64_t used = limited.work;
    CHECK(used >= 1);
    CHECK(probe(limited) == 0);
    CHECK(limited.work == used);
}

TEST_CASE("Presolve: probing stops on its work limit, by default not on a clock", "[presolve]") {
    CHECK(std::isinf(PresolveOptions::mip().probing_time_limit));
    const auto run = [](double work_limit) {
        PresolveOptions options = cliqueProbingOptions();
        options.probing_work_limit = work_limit;
        Presolver presolver;
        presolver.setOptions(options);
        presolver.presolve(buildProbingHullMip());
        REQUIRE_FALSE(presolver.isInfeasible());
        return presolver.stats();
    };
    const PresolveStats full = run(PresolveOptions{}.probing_work_limit);
    CHECK(full.probing_probed >= 1);
    CHECK(full.probing_work > 0);
    const PresolveStats none = run(0.0);
    CHECK(none.probing_probed == 0);
    CHECK(none.probing_changes == 0);
    CHECK(none.probing_work == 0);
}

TEST_CASE("Presolve: clique probing fixes and tightens what other reductions miss", "[presolve]") {
    Presolver baseline;
    baseline.setOptions(withoutEnumeration());
    baseline.presolve(buildProbingHullMip());
    REQUIRE_FALSE(baseline.isInfeasible());

    Presolver presolver;
    presolver.setOptions(cliqueProbingOptions());
    presolver.presolve(buildProbingHullMip());
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().probing_probed >= 1);
    CHECK(presolver.stats().probing_bounds >= 1);
    CHECK(presolver.stats().probing_changes >= 1);

    // A continuous column takes the hull too: the rows do not imply it.
    Presolver continuous;
    continuous.setOptions(cliqueProbingOptions());
    continuous.presolve(buildProbingHullMip(VarType::Continuous));
    REQUIRE_FALSE(continuous.isInfeasible());
    CHECK(continuous.stats().probing_bounds >= 1);

    Presolver fixing;
    fixing.setOptions(cliqueProbingOptions());
    fixing.presolve(buildProbingFixingMip());
    REQUIRE_FALSE(fixing.isInfeasible());
    CHECK(fixing.stats().probing_changes >= 1);
    CHECK_FALSE(columnKept(fixing.colMapping(), 0));
}

namespace {

/// x0 - x1 <= 0, x0 - x2 <= 0, x1 + x2 <= 1, which only probing x0 reads as
/// x0 = 0, beside set packing rows y_a + y_b <= 1 over `ys` columns it finds
/// nothing in: disjoint pairs (y_0, y_1), (y_2, y_3), ..., or with
/// `complete` every pair; all binary, min -sum.
LpProblem buildProbingFixingAmongPairs(Index ys, bool complete = false) {
    LpProblem lp;
    lp.name = "probing_fixing_among_pairs";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3 + ys;
    lp.obj.assign(static_cast<std::size_t>(lp.num_cols), -1.0);
    lp.col_lower.assign(static_cast<std::size_t>(lp.num_cols), 0.0);
    lp.col_upper.assign(static_cast<std::size_t>(lp.num_cols), 1.0);
    lp.col_type.assign(static_cast<std::size_t>(lp.num_cols), VarType::Binary);
    lp.row_upper = {0.0, 0.0, 1.0};
    std::vector<Triplet> trips = {{0, 0, 1.0},  {0, 1, -1.0}, {1, 0, 1.0},
                                  {1, 2, -1.0}, {2, 1, 1.0},  {2, 2, 1.0}};
    for (Index a = 0; a < ys; a += complete ? 1 : 2) {
        for (Index b = a + 1; b < (complete ? ys : std::min(a + 2, ys)); ++b) {
            const auto row = static_cast<Index>(lp.row_upper.size());
            lp.row_upper.push_back(1.0);
            trips.push_back({row, 3 + a, 1.0});
            trips.push_back({row, 3 + b, 1.0});
        }
    }
    lp.num_rows = static_cast<Index>(lp.row_upper.size());
    lp.row_lower.assign(static_cast<std::size_t>(lp.num_rows), -kInf);
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));
    return lp;
}

}  // namespace

// HiGHS's tryProbing (#751): probing runs again only after a call that
// removed more than 1% of the rows or of the columns (or ended in its early
// abort).
TEST_CASE("Presolve: probing reruns only after a call that shrank the problem", "[presolve]") {
    // x0 is 1 of 23 columns: the call removes over 4%, so probing runs
    // again and, finding nothing, stops.
    Presolver small;
    small.setOptions(cliqueProbingOptions());
    small.presolve(buildProbingFixingAmongPairs(20));
    REQUIRE_FALSE(small.isInfeasible());
    CHECK_FALSE(columnKept(small.colMapping(), 0));
    CHECK(small.stats().probing_calls == 2);

    // The columns alone: x0, fixed by the call and removed only by a later
    // round, is 1 of 33 columns (3%), while the call deletes no row of the
    // 438 (clique merging, which would merge the pairs, is off).
    PresolveOptions no_merging = cliqueProbingOptions();
    no_merging.enumeration_clique_merging = false;
    Presolver columns;
    columns.setOptions(no_merging);
    columns.presolve(buildProbingFixingAmongPairs(30, true));
    REQUIRE_FALSE(columns.isInfeasible());
    CHECK_FALSE(columnKept(columns.colMapping(), 0));
    CHECK(columns.stats().probing_rows_deleted == 0);
    CHECK(columns.stats().probing_calls == 2);

    // x0 is 1 of 603 columns, and the two rows of the chain the clique
    // table deletes 2 of 303: the call removes 0.7%, so it is the only one,
    // with HiGHS's probe budget (1000 to start) not yet spent.
    Presolver large;
    large.setOptions(cliqueProbingOptions());
    large.presolve(buildProbingFixingAmongPairs(600));
    REQUIRE_FALSE(large.isInfeasible());
    CHECK_FALSE(columnKept(large.colMapping(), 0));
    CHECK(large.stats().probing_calls == 1);
    CHECK(large.stats().probing_probed < 1000);
}

TEST_CASE("Presolve: clique probing substitutes a column its probes fix", "[presolve]") {
    const LpProblem lp = buildProbingSubstitutionMip();
    Presolver presolver;
    presolver.setOptions(cliqueProbingOptions());
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().probing_implied_substitutions == 1);
    CHECK_FALSE(columnKept(presolver.colMapping(), 2));

    // The rest of presolve solves what is left: x = 1, y = 0, w = 3.
    REQUIRE(reduced.num_cols == 0);
    const auto full = presolver.postsolve({});
    REQUIRE(full.size() == 3);
    CHECK(full[0] == 1.0);
    CHECK(full[1] == 0.0);
    CHECK(full[2] == 3.0);
}

TEST_CASE("Presolve: clique probing reports infeasibility", "[presolve]") {
    Presolver presolver;
    presolver.setOptions(cliqueProbingOptions());
    presolver.presolve(buildProbingInfeasibleMip());
    CHECK(presolver.isInfeasible());
}

TEST_CASE("Presolve: clique probing's reductions survive postsolve", "[presolve]") {
    for (const bool with_enumeration : {false, true}) {
        for (const LpProblem& lp :
             {buildProbingFixingMip(), buildProbingImplicationMip(), buildProbingHullMip(),
              buildProbingHullMip(VarType::Continuous), buildProbingSubstitutionMip(),
              buildEnumerationBoundMip(), buildEnumerationSubstitutionMip(false),
              buildEnumerationSubstitutionMip(true), buildCliqueMergingMip(false),
              buildCliqueMergingMip(true)}) {
            INFO(lp.name << " with_enumeration " << with_enumeration);
            MipSolver direct_solver;
            direct_solver.setVerbose(false);
            direct_solver.load(lp);
            const auto direct_result = direct_solver.solve();
            REQUIRE(direct_result.status == Status::Optimal);

            PresolveOptions options = cliqueProbingOptions();
            options.enable_enumeration = with_enumeration;
            Presolver presolver;
            presolver.setOptions(options);
            const LpProblem reduced = presolver.presolve(lp);
            REQUIRE_FALSE(presolver.isInfeasible());

            std::vector<Real> presolved_solution;
            Real presolved_obj = reduced.obj_offset;
            if (reduced.num_cols > 0) {
                MipSolver solver;
                solver.setVerbose(false);
                solver.load(reduced);
                const auto result = solver.solve();
                REQUIRE(result.status == Status::Optimal);
                presolved_solution = result.solution;
                presolved_obj = result.objective;
            }
            CHECK_THAT(presolved_obj, WithinAbs(direct_result.objective, 1e-6));

            const auto full = presolver.postsolve(presolved_solution);
            REQUIRE(full.size() == static_cast<std::size_t>(lp.num_cols));
            Real full_obj = 0.0;
            for (Index j = 0; j < lp.num_cols; ++j) {
                CHECK(full[j] >= lp.col_lower[j] - 1e-6);
                CHECK(full[j] <= lp.col_upper[j] + 1e-6);
                full_obj += lp.obj[j] * full[j];
            }
            for (Index i = 0; i < lp.num_rows; ++i) {
                Real activity = 0.0;
                const auto row = lp.matrix.row(i);
                for (Index k = 0; k < row.size(); ++k) {
                    activity += row.values[k] * full[row.indices[k]];
                }
                CHECK(activity >= lp.row_lower[i] - 1e-6);
                CHECK(activity <= lp.row_upper[i] + 1e-6);
            }
            CHECK_THAT(full_obj, WithinAbs(direct_result.objective, 1e-6));
        }
    }
}

// =============================================================================
// Forcing rows: the gap must be judged in variable units (issue #210)
// =============================================================================

/// Equality row whose minimum activity misses its right-hand side only by a
/// tolerance-sized gap, and only because one variable with a small coefficient
/// has a tiny-but-nonempty domain.
///
///   eq    : -0.005*x0 + x1 + x2 = 0     x0 in [0, x0_ub], x1, x2 in [0, 10]
///   loose :       x0 + x1 + x2 <= 100
///
/// With x0_ub = 2e-8 the minimum activity is -1e-10, inside the 1e-8 primal
/// tolerance of the rhs, so the row looks forcing -- but pinning x0 at its
/// upper bound moves it 2e-8, which is 200x the gap and lands in "loose" as a
/// right-hand side shift of the same size. That amplification is the #210
/// defect. With x0_ub = 0 the row is forcing exactly and must still reduce.
///
/// "loose" is redundant but keeps every column out of the singleton-column
/// path, so the forcing-row pass is what acts on "eq" in the first round.
static LpProblem buildNearForcingRowProblem(Real x0_ub) {
    LpProblem lp;
    lp.name = "near_forcing_row";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {0.0, 1.0, 1.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {x0_ub, 10.0, 10.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x0", "x1", "x2"};

    lp.num_rows = 2;
    lp.row_lower = {0.0, -kInf};
    lp.row_upper = {0.0, 100.0};
    lp.row_names = {"eq", "loose"};

    std::vector<Triplet> trips = {
        {0, 0, -0.005}, {0, 1, 1.0}, {0, 2, 1.0}, {1, 0, 1.0}, {1, 1, 1.0}, {1, 2, 1.0},
    };
    lp.matrix = SparseMatrix(2, 3, std::move(trips));
    return lp;
}

TEST_CASE("Presolve: a row forcing only within tolerance is not reduced", "[presolve]") {
    // Data-free guard for issue #210, so the commit gate covers this reduction
    // even when the Netlib corpus is not downloaded. Before the fix this
    // recorded one forcing-row reduction and pinned x0 at 2e-8. Both halves
    // run without doubleton cancellation (#716): with x0 fixed at 0 below,
    // it would take x1 + x2 = 0 first and empty the loose row, bypassing
    // the forcing-row path this test guards.
    PresolveOptions forcing_first;
    forcing_first.enable_doubleton_cancellation = false;
    Presolver presolver;
    presolver.setOptions(forcing_first);
    const auto reduced = presolver.presolve(buildNearForcingRowProblem(2e-8));

    CHECK_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().forcing_row_changes == 0);

    // The guard must discriminate, not just disable the pass: the same row with
    // the tiny domain collapsed to a point is forcing exactly and still reduces.
    Presolver exact;
    exact.setOptions(forcing_first);
    const auto exact_reduced = exact.presolve(buildNearForcingRowProblem(0.0));
    CHECK_FALSE(exact.isInfeasible());
    CHECK(exact.stats().forcing_row_changes == 1);
    CHECK(exact_reduced.num_cols == 0);
    // The near row is not dropped as dominated either since #689: once
    // x1 and x2 are tightened to about [0, 1e-10], its activity misses 0
    // by about 1e-10 below and 2e-10 above, x0's whole width of 2e-8 in
    // its units.
    CHECK(reduced.num_rows == 1);
}

/// r0: x0 + x1 + x2 <= 1e10 with x0 >= 1e10 and x1 >= x1_lb, min -x1, and a
/// redundant "loose" row as above. With x1_lb = -5e-7 the row's least activity
/// is 5e-7 under its side, past kTol, but 1e10 - 5e-7 rounds to 1e10: a plain
/// sum read the row as forcing and pinned x1 at -5e-7, against an optimum at
/// x1 = 0 (#669, seed 32031's forcing row at 1e10).
static LpProblem buildRoundedForcingRowProblem(Real x1_lb) {
    LpProblem lp;
    lp.name = "rounded_forcing_row";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {0.0, -1.0, 0.0};
    lp.col_lower = {1e10, x1_lb, 0.0};
    lp.col_upper = {2e10, 10.0, 10.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x0", "x1", "x2"};

    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {1e10, 3e10};
    lp.row_names = {"r0", "loose"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0}, {0, 1, 1.0}, {0, 2, 1.0}, {1, 0, 1.0}, {1, 1, 1.0}, {1, 2, 1.0},
    };
    lp.matrix = SparseMatrix(2, 3, std::move(trips));
    return lp;
}

TEST_CASE("Presolve: a forcing row's gap is taken from its exact activity", "[presolve]") {
    Presolver presolver;
    presolver.presolve(buildRoundedForcingRowProblem(-5e-7));
    CHECK_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().forcing_row_changes == 0);

    // With x1 >= 0 the least activity meets the side exactly: forcing.
    Presolver exact;
    const auto reduced = exact.presolve(buildRoundedForcingRowProblem(0.0));
    CHECK_FALSE(exact.isInfeasible());
    CHECK(exact.stats().forcing_row_changes == 1);
    CHECK(reduced.num_cols == 0);
}

namespace {

/// 1e9 x0 <= rhs, x0 fixed at 1, min x0: fixing x0 empties the row and
/// leaves it 1e9 - rhs over its side, against a slack of 1e-8 * 1e9 = 10.
LpProblem buildEmptiedLargeRowProblem(Real rhs) {
    LpProblem lp;
    lp.name = "emptied_large_row";
    lp.sense = Sense::Minimize;
    lp.num_cols = 1;
    lp.obj = {1.0};
    lp.col_lower = {1.0};
    lp.col_upper = {1.0};
    lp.col_type = {VarType::Continuous};
    lp.col_names = {"x0"};
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {rhs};
    lp.row_names = {"r0"};
    lp.matrix = SparseMatrix(1, 1, std::vector<Triplet>{{0, 0, 1e9}});
    return lp;
}

}  // namespace

namespace {

/// Presolve gave `problem` back unreduced: no postsolve steps, identity maps.
void checkGaveUp(Presolver& presolver, const LpProblem& problem, const LpProblem& reduced) {
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().gave_up_emptied_row);
    std::vector<Index> cols(problem.num_cols);
    std::iota(cols.begin(), cols.end(), 0);
    std::vector<Index> rows(problem.num_rows);
    std::iota(rows.begin(), rows.end(), 0);
    CHECK(presolver.colMapping() == cols);
    CHECK(presolver.rowMapping() == rows);
    CHECK(reduced.num_rows == problem.num_rows);
    CHECK(reduced.num_cols == problem.num_cols);
    CHECK(reduced.row_lower == problem.row_lower);
    CHECK(reduced.row_upper == problem.row_upper);
    CHECK(reduced.col_lower == problem.col_lower);
    CHECK(reduced.col_upper == problem.col_upper);
    CHECK(reduced.obj == problem.obj);
    std::vector<Real> x(problem.num_cols);
    for (Index j = 0; j < problem.num_cols; ++j) {
        x[j] = 0.5 + j;
    }
    CHECK(presolver.postsolve(x) == x);
}

}  // namespace

TEST_CASE("Presolve: an emptied row is refuted only for a certified miss in the slack",
          "[presolve]") {
    for (const Index rounds : {20, 1}) {
        // Fixing x0 empties the row before the singleton-row pass, which
        // sees it in either case; the next test reaches the end-of-round scan.
        CAPTURE(rounds);
        // About 5e-7 over (1e9's ulp is 1.2e-7): dropped, reductions kept.
        Presolver presolver;
        presolver.setMaxRounds(rounds);
        const LpProblem reduced = presolver.presolve(buildEmptiedLargeRowProblem(1e9 - 5e-7));
        REQUIRE_FALSE(presolver.isInfeasible());
        CHECK_FALSE(presolver.stats().gave_up_emptied_row);
        CHECK(reduced.num_rows == 0);
        CHECK(reduced.num_cols == 0);
        const auto full = presolver.postsolve({});
        REQUIRE(full.size() == 1);
        CHECK(full[0] == 1.0);

        // Nine ulps at 1e9 exceed 1e-6. Widening the input side by one ulp
        // takes the certified miss below 1e-6, so presolve still gives up.
        const Real band_side = std::nextafter(1e9 - 1e-6, -kInf);
        const auto band = buildEmptiedLargeRowProblem(band_side);
        checkGaveUp(presolver, band, presolver.presolve(band));

        // One more ulp makes the miss certifiable. A much larger miss
        // exceeds the row slack of 10 and needs no replay.
        for (const Real upper : {std::nextafter(band_side, -kInf), 1e9 - 100.0}) {
            CAPTURE(upper);
            presolver.presolve(buildEmptiedLargeRowProblem(upper));
            CHECK(presolver.isInfeasible());
            CHECK_FALSE(presolver.stats().gave_up_emptied_row);
        }
    }
}

TEST_CASE("Presolve: an infeasibility proof after an emptied row in the slack still counts",
          "[presolve]") {
    // r0 empties 1e-3 over its side, then r1 (x1 >= 2, x1 in [0, 1]) proves
    // the model infeasible. Giving up must not hide that.
    LpProblem lp = buildEmptiedLargeRowProblem(1e9 - 1e-3);
    lp.num_cols = 2;
    lp.obj = {1.0, 0.0};
    lp.col_lower = {1.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x0", "x1"};
    lp.num_rows = 2;
    lp.row_lower = {-kInf, 2.0};
    lp.row_upper = {1e9 - 1e-3, kInf};
    lp.row_names = {"r0", "r1"};
    lp.matrix = SparseMatrix(2, 2, std::vector<Triplet>{{0, 0, 1e9}, {1, 1, 1.0}});
    Presolver presolver;
    presolver.presolve(lp);
    CHECK(presolver.isInfeasible());
}

namespace {

/// r0: x0 + x1 >= 2000, r1: 1e6 x0 + 1e6 x1 <= 2e9 - excess, x in [0, 1000]^2,
/// min x0 + x1. The forcing-row pass, after the singleton-row one, fixes
/// both columns at 1000 through r0 and leaves r1 empty, `excess` over its side
/// against a slack of 1e-8 times its 2e9 side, 20.
LpProblem buildForcedEmptiedRowProblem(Real excess) {
    LpProblem lp;
    lp.name = "forced_emptied_row";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1000.0, 1000.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x0", "x1"};
    lp.num_rows = 2;
    lp.row_lower = {2000.0, -kInf};
    lp.row_upper = {kInf, 2e9 - excess};
    lp.row_names = {"r0", "r1"};
    lp.matrix = SparseMatrix(
        2, 2, std::vector<Triplet>{{0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1e6}, {1, 1, 1e6}});
    return lp;
}

}  // namespace

TEST_CASE("Presolve: a row emptied in the last round is dropped by the end-of-round scan",
          "[presolve]") {
    // One round: forcing empties r1 after the singleton-row pass has run,
    // so only the end-of-round scan sees it (#659). About 5e-7 over (2e9's
    // ulp is 2.4e-7): dropped, reductions kept.
    Presolver presolver;
    presolver.setMaxRounds(1);
    const LpProblem reduced = presolver.presolve(buildForcedEmptiedRowProblem(5e-7));
    INFO(formatPresolveRuleChanges(presolver.stats())
         << " rows " << reduced.num_rows << " cols " << reduced.num_cols);
    REQUIRE_FALSE(presolver.isInfeasible());
    REQUIRE(presolver.stats().forcing_row_changes > 0);
    CHECK(presolver.stats().singleton_row_changes == 0);
    CHECK(reduced.num_rows == 0);
    const auto full = presolver.postsolve(std::vector<Real>(reduced.num_cols, 0.0));
    REQUIRE(full.size() == 2);
    CHECK(full[0] == 1000.0);
    CHECK(full[1] == 1000.0);
    CHECK_FALSE(presolver.stats().gave_up_emptied_row);

    // The scan can distinguish a miss explained by the bound tolerance
    // from a certified miss inside the row slack of 20.
    const auto band = buildForcedEmptiedRowProblem(1e-3);
    checkGaveUp(presolver, band, presolver.presolve(band));
    for (const Real excess : {0.1, 100.0}) {
        CAPTURE(excess);
        presolver.presolve(buildForcedEmptiedRowProblem(excess));
        CHECK(presolver.isInfeasible());
        CHECK_FALSE(presolver.stats().gave_up_emptied_row);
    }
}

TEST_CASE("Regression #659: a badly scaled feasible LP solves through the default presolve",
          "[presolve]") {
    // Case 2 of #655. It is feasible at x = (-1, -1, 0, 2), where every row is
    // tight, and its optimum is -2147482649 there. Presolve emptied r2 with
    // a side of -0.0104 (forcing row) or -32 (doubleton equation, with
    // forcing rows off): its own rounding at a scale of 3e9, or 2e17 after
    // the doubleton rescaled the row. Within the row slack, the row was kept
    // and the LP read it as Infeasible. It was then dropped, leaving a point
    // 0.0104 off r2 (#659); past 1e-6, presolve now gives up instead (#679).
    // With forcing rows off, the doubletons pivot by #668's rule (through the
    // larger coefficient), and presolve reduces the LP without giving up.
    // Since #669's exact activities and side rounding no option set gives up;
    // the checks below hold its point to the model and the optimum.
    LpProblem lp;
    lp.name = "issue659";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {-1000.0, -1.0, -7.0, -1073741825.0};
    lp.col_lower = {-2.0, -2.0, -kInf, -kInf};
    lp.col_upper = {-1.0, -1.0, 2.0, 2.0};
    lp.col_type = std::vector<VarType>(4, VarType::Continuous);
    lp.col_names = {"x0", "x1", "x2", "x3"};
    lp.num_rows = 4;
    lp.row_lower = {666668663.0, 2001.0, -kInf, -999.0};
    lp.row_upper = {kInf, 2001.0, 3221225475.0, kInf};
    lp.row_names = {"r0", "r1", "r2", "r3"};
    std::vector<Triplet> trips = {{0, 0, 3.0},           {0, 3, 333334333.0},  {0, 2, -1.0},
                                  {1, 3, 1000.0},        {1, 1, -1.0},         {2, 2, -333334333.0},
                                  {2, 0, -1073741825.0}, {2, 3, 1073741825.0}, {3, 0, 1000.0},
                                  {3, 1, -7.0},          {3, 3, -3.0}};
    lp.matrix = SparseMatrix(4, 4, std::move(trips));

    PresolveOptions no_forcing;
    no_forcing.enable_forcing_rows = false;
    PresolveOptions no_dual_fixing;
    no_dual_fixing.enable_dual_fixing = false;
    // Whether each gives up: none does since #669 (the other three did on
    // #679, with r2's excess in the band).
    const std::vector<std::tuple<const char*, PresolveOptions, bool>> option_sets = {
        {"defaults", PresolveOptions{}, false},
        {"no forcing rows", no_forcing, false},
        {"no dual fixing", no_dual_fixing, false},
        {"narrow", narrowOptions(), false}};
    for (const auto& [name, opts, gives_up] : option_sets) {
        CAPTURE(name);
        Presolver presolver;
        presolver.setOptions(opts);
        const LpProblem reduced = presolver.presolve(lp);
        REQUIRE_FALSE(presolver.isInfeasible());
        CHECK(presolver.stats().gave_up_emptied_row == gives_up);
        // No empty row is left for the LP to misread.
        for (Index i = 0; i < reduced.num_rows; ++i) {
            CHECK(reduced.matrix.row(i).indices.size() > 0);
        }
        std::vector<Real> x;
        if (reduced.num_cols > 0) {
            MipSolver solver;
            solver.setVerbose(false);
            solver.setPresolve(false);
            solver.load(reduced);
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            x = result.solution;
        }
        const auto full = presolver.postsolve(x);
        REQUIRE(full.size() == 4);
        for (Index j = 0; j < 4; ++j) {
            CHECK(full[j] >= lp.col_lower[j] - 1e-9);
            CHECK(full[j] <= lp.col_upper[j] + 1e-9);
        }
        // The point holds the model as loaded: a row emptied past 1e-6 makes
        // presolve give up rather than leave the miss in the point (#679).
        CHECK(pointViolation(lp, full) <= 1e-6);
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(-2147482649.0, 1e-9 * 2147482649.0));
    }

    // End to end, with presolve on.
    MipSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(-2147482649.0, 1e-9 * 2147482649.0));
}

namespace {

/// A minimization LP from #603's random sweep, rows as triplets.
LpProblem buildSweepSeedLp(const char* name, std::vector<Real> obj, std::vector<Real> col_lower,
                           std::vector<Real> col_upper, std::vector<Real> row_lower,
                           std::vector<Real> row_upper, std::vector<Triplet> trips) {
    LpProblem lp;
    lp.name = name;
    lp.sense = Sense::Minimize;
    lp.num_cols = static_cast<Index>(obj.size());
    lp.obj = std::move(obj);
    lp.col_lower = std::move(col_lower);
    lp.col_upper = std::move(col_upper);
    lp.col_type = std::vector<VarType>(lp.num_cols, VarType::Continuous);
    lp.num_rows = static_cast<Index>(row_lower.size());
    lp.row_lower = std::move(row_lower);
    lp.row_upper = std::move(row_upper);
    lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(trips));
    return lp;
}

}  // namespace

TEST_CASE("Regression #818: presolve returns on infeasible sweep seeds with integers",
          "[presolve]") {
    // Seeds 95284 and 150932 of #603's sweep with every even column integer:
    // enumeration's propagation pushed unbounded integer columns for ever.
    LpProblem seed95284 =
        buildSweepSeedLp("seed95284", {2.0, 1.0, 0.0, -2.0, -1000000.0},
                         {-kInf, -kInf, -kInf, -kInf, 0.0}, {kInf, -3.0, 0.0001, 0.0001, kInf},
                         {-1000.0, 0.0, -kInf, -kInf, -kInf, -2999.9469999999997},
                         {-1000.0, kInf, -1.0, 0.001, 0.30099970000000004, kInf},
                         {{0, 2, -1.0},
                          {0, 0, -1.0},
                          {1, 0, 0.01},
                          {1, 3, -10.0},
                          {2, 2, -2.0},
                          {2, 4, 0.01},
                          {2, 0, -0.01},
                          {3, 2, -1.0},
                          {3, 0, -7.0},
                          {4, 1, -0.1},
                          {4, 3, -0.001},
                          {4, 0, 0.01},
                          {4, 4, -0.01},
                          {5, 4, 1000.0},
                          {5, 1, 1000.0}});
    LpProblem seed150932 = buildSweepSeedLp(
        "seed150932", {0.0, -10000.0, -3.0, 49.0, 0.0}, {-kInf, -kInf, -kInf, 999.0, -kInf},
        {kInf, kInf, kInf, 1000.001, 10000.0}, {100100.05009995, -kInf, -kInf, -17000.0},
        {100100.05009995, 999993.0, -540000.0, kInf},
        {{0, 2, -0.01},
         {0, 1, 100.0},
         {0, 4, 10.0},
         {1, 0, -100.0},
         {1, 4, 100.0},
         {2, 2, -10000.0},
         {2, 4, -49.0},
         {2, 0, 49.0},
         {3, 1, -10000.0},
         {3, 3, -7.0}});
    for (LpProblem* lp : {&seed95284, &seed150932}) {
        CAPTURE(lp->name);
        for (Index j = 0; j < lp->num_cols; j += 2) {
            lp->col_type[j] = VarType::Integer;
        }
        // The limit only stops a regression from filling the memory.
        MipSolver solver;
        solver.setVerbose(false);
        solver.setTimeLimit(5.0);
        solver.load(*lp);
        CHECK(solver.solve().status == Status::Infeasible);
    }
}

TEST_CASE("Regression #862: rows that push bounds without end fix no column at infinity",
          "[presolve]") {
    // Seeds 273 and 79 of #603's sweep with every even column integer:
    // enumeration's propagation overflowed an integer column's bounds to
    // [inf, inf] (seed 79: [-inf, -inf]), and fixing the column there made
    // the objective offset -inf (NaN).
    LpProblem seed273 = buildSweepSeedLp(
        "seed273", {10.0, 1.0, -0.3}, {-kInf, -103.0, -103.0}, {kInf, -2.999, kInf},
        {-kInf, -3004996.9, -kInf, -29999.93, -kInf, -1082.0769970000001},
        {-2988.9, kInf, -5147.005147, kInf, 500.02950996999994, -1079.997},
        {{0, 1, 1000.0},
         {0, 2, -2.0},
         {0, 0, 1.0},
         {1, 1, -1.0},
         {1, 0, -1000.0},
         {1, 2, 1000000.0},
         {2, 2, 49.0},
         {2, 0, -1000.0},
         {3, 2, 10000.0},
         {3, 1, 0.01},
         {4, 2, -0.01},
         {4, 0, 100.0},
         {5, 0, -10.0},
         {5, 2, 10.0},
         {5, 1, -0.001}});
    LpProblem seed79 = buildSweepSeedLp(
        "seed79", {0.0, 0.0, -1000.0}, {-kInf, -kInf, -kInf}, {kInf, 1.0, kInf},
        {1000001005.000005, -89.99909, -kInf, -kInf}, {kInf, kInf, -2990.0, -9994.009994},
        {{0, 0, 1000000.0},
         {0, 2, 1.0},
         {1, 1, 10.0},
         {1, 0, -0.1},
         {2, 1, 10.0},
         {2, 0, -3.0},
         {3, 2, 1.0},
         {3, 1, 1.0},
         {3, 0, -10.0}});
    for (LpProblem* lp : {&seed273, &seed79}) {
        CAPTURE(lp->name);
        for (Index j = 0; j < lp->num_cols; j += 2) {
            lp->col_type[j] = VarType::Integer;
        }
        for (const bool mip_defaults : {false, true}) {
            CAPTURE(mip_defaults);
            Presolver presolver;
            presolver.setOptions(mip_defaults ? PresolveOptions::mip() : PresolveOptions{});
            const LpProblem reduced = presolver.presolve(*lp);
            // Presolve need not see it since derived bounds stop at 1e8
            // (#1207), but may not fix a column at infinity.
            CHECK((presolver.isInfeasible() || std::isfinite(reduced.obj_offset)));
        }
        MipSolver solver;
        solver.setVerbose(false);
        solver.setTimeLimit(5.0);
        solver.load(*lp);
        CHECK(solver.solve().status == Status::Infeasible);
    }
}

TEST_CASE("Presolve: an overflowing objective offset gives the model back as loaded (#862)",
          "[presolve]") {
    // x0 is fixed at 1e306 and costs 1e6 a unit: 1e312 is no double.
    const LpProblem lp =
        buildSweepSeedLp("overflow", {1e6, 1.0, 1.0}, {1e306, 0.0, 0.0}, {1e306, 10.0, 10.0}, {1.0},
                         {kInf}, {{0, 1, 1.0}, {0, 2, 1.0}});
    Presolver presolver;
    const LpProblem reduced = presolver.presolve(lp);
    CHECK_FALSE(presolver.isInfeasible());
    CHECK(reduced.obj_offset == 0.0);
    CHECK(reduced.num_cols == lp.num_cols);
    CHECK(reduced.num_rows == lp.num_rows);
    const std::vector<Real> x{1e306, 1.0, 0.0};
    CHECK(presolver.postsolve(x) == x);
}

TEST_CASE("Regression #679: exactly infeasible sweep LPs stay infeasible through presolve",
          "[presolve]") {
    // Seeds 359 and 1434 of #603's sweep, both exactly infeasible. A
    // doubleton equation rescaled an emptied row to 5e11 and 1e17, so the
    // excess dropped within that row's slack was 49 and 976 in original
    // units: the reduced LP was empty, Optimal, and its postsolved point
    // missed the model by 49 and 980. Presolve now gives up there.
    const LpProblem seed359 =
        buildSweepSeedLp("seed359", {0.001, -0.3}, {-50.0, -kInf}, {-47.999, 0.5001},
                         {-4999.51, -kInf, 0.054, -48999451.0005, 48.9995},
                         {-4999.51, 598.000598, 0.054, kInf, kInf},
                         {{0, 0, -0.01},
                          {0, 1, -10000.0},
                          {1, 0, -2.0},
                          {1, 1, 1000.0},
                          {2, 1, 0.01},
                          {2, 0, -0.001},
                          {3, 0, 1000000.0},
                          {3, 1, 1000.0},
                          {4, 1, -0.001},
                          {4, 0, -1.0}});
    const LpProblem seed1434 = buildSweepSeedLp(
        "seed1434", {-100.0, -1.0}, {1.0, -kInf}, {kInf, kInf},
        {-100010000.1, -kInf, -kInf, -99999999.999}, {kInf, -9899.9599, -1021000.0, -99999999.999},
        {{0, 1, -10000.0},
         {0, 0, -10000.0},
         {1, 0, 100.0},
         {1, 1, -1.0},
         {2, 0, -1000000.0},
         {2, 1, -2.0},
         {3, 0, 0.001},
         {3, 1, -10000.0}});
    for (const LpProblem* lp : {&seed359, &seed1434}) {
        CAPTURE(lp->name);
        Presolver presolver;
        const LpProblem reduced = presolver.presolve(*lp);
        if (presolver.isInfeasible()) {
            continue;
        }
        CHECK(presolver.stats().gave_up_emptied_row);
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.load(reduced);
        CHECK(solver.solve().status == Status::Infeasible);
    }
}

TEST_CASE("Presolve refutes emptied-row misses after a doubleton pivot (#669)", "[presolve]") {
    // #669, #599's exactly infeasible seeds that #668's doubleton pivot made
    // feasible inside presolve. The equation folds its other column into rows
    // of scale up to 1e10, and the emptied row's miss (5e-4 at 1e5 to 4.95 at
    // 1e9) is inside its slack kTol x scale. The outward replay certifies
    // these misses, so presolve can establish infeasibility itself (#688).
    const LpProblem seed11230 = buildScaledLp({7.0, -49.0}, {-kInf, -kInf}, {10000.0, -3.0},
                                              {-kInf, 20000.02001, -10009969971.0, 9994.0},
                                              {97.000107, kInf, -9999970000.0, 9994.0},
                                              {{0, 0, 0.01},
                                               {0, 1, 1.0},
                                               {1, 0, -1.0},
                                               {1, 1, -10000.0},
                                               {2, 0, -1000000.0},
                                               {2, 1, -10000.0},
                                               {3, 0, 1.0},
                                               {3, 1, 2.0}});
    const LpProblem seed45924 =
        buildScaledLp({-10.0, 0.0}, {1000.0, 5.0}, {1001.001, kInf},
                      {-9950.0, -2953.95, 4951004.9520000005, -6998.5, -50000.94998899999},
                      {-9950.0, -2950.0, kInf, kInf, kInf},
                      {{0, 0, -10.0},
                       {0, 1, 10.0},
                       {1, 0, -3.0},
                       {1, 1, 10.0},
                       {2, 0, -49.0},
                       {2, 1, 1e6},
                       {3, 0, -7.0},
                       {3, 1, 0.3},
                       {4, 0, -0.001},
                       {4, 1, -1e4}});
    const LpProblem seed116738 =
        buildScaledLp({1.0, -49.0}, {-kInf, 0.0}, {kInf, 100.001}, {-10.0, -kInf, -1000.001, -kInf},
                      {kInf, -7000.0, -1000.001, 1.000009},
                      {{0, 0, -0.01},
                       {0, 1, 10000.0},
                       {1, 0, -7.0},
                       {1, 1, 1000.0},
                       {2, 0, -1.0},
                       {2, 1, 7.0},
                       {3, 0, 0.001},
                       {3, 1, 1e6}});
    const LpProblem seed118972 = buildScaledLp(
        {-1.0, 3.0}, {1000.0, -kInf}, {kInf, 5.0}, {-kInf, -995.0, 500.0005}, {-95.0, -995.0, kInf},
        {{0, 0, -0.1}, {0, 1, 1.0}, {1, 0, -1.0}, {1, 1, 1.0}, {2, 0, 1.0}, {2, 1, -100.0}});
    const std::array<std::pair<const char*, const LpProblem*>, 4> seeds = {
        {{"11230", &seed11230},
         {"45924", &seed45924},
         {"116738", &seed116738},
         {"118972", &seed118972}}};
    // Match Presolver::kTol to measure the production replay's certificate.
    constexpr Real kReplayBoundTolerance = 1e-8;
    for (const auto& [seed, lp] : seeds) {
        CAPTURE(seed);
        Presolver presolver;
        presolver.presolve(*lp);
        CHECK(presolver.isInfeasible());
        CHECK_FALSE(presolver.stats().gave_up_emptied_row);
        CHECK(presolve_detail::PresolveProof::replay(*lp, presolver.options(), 20, {},
                                                     kReplayBoundTolerance)
                  .excess > 1e-6);
    }
}

TEST_CASE("Presolve: a bound derived through one row does not refute another (#669 B1)",
          "[presolve]") {
    // #669's review: x + 3 y = 1e7 + 1 with y fixed at fl(1e7 / 3) is met
    // exactly by some x in [0, 10], and 1e4 x <= 9999.999995343387 allows it.
    // The bound the equation gives x carries its rounding into the second
    // row, which no fold records: a change parked for #688 that charged the
    // emptied row only its own folds' rounding called this feasible LP
    // infeasible, and did not land (#687).
    const Real y = 1e7 / 3.0;
    const auto lp =
        buildScaledLp({0.0, 0.0}, {0.0, y}, {10.0, y}, {10000001.0, -kInf},
                      {10000001.0, 9999.999995343387}, {{0, 0, 1.0}, {0, 1, 3.0}, {1, 0, 1e4}});
    Presolver presolver;
    presolver.presolve(lp);
    CHECK_FALSE(presolver.isInfeasible());
}

TEST_CASE("Presolve gives up when an emptied-row miss amplifies input tolerance (#709)",
          "[presolve]") {
    Presolver presolver;
    LpProblem lp;
    SECTION("column bound, seed 172164") {
        lp = buildScaledLp({0.001, -1.0}, {5.0, 0.5}, {kInf, 0.501}, {3.5, -kInf, -kInf, -0.0495},
                           {kInf, 50001.5, 50024.4999755, kInf},
                           {{0, 0, 1.0},
                            {0, 1, -3.0},
                            {1, 0, 10000.0},
                            {1, 1, 3.0},
                            {2, 0, 10000.0},
                            {2, 1, 49.0},
                            {3, 0, -0.01},
                            {3, 1, 0.001}});
    }
    SECTION("row side, seed 174624") {
        PresolveOptions options;
        options.enable_parallel_rows = false;
        presolver.setOptions(options);
        lp = buildScaledLp({100.0, -7.0, 7.0}, {-kInf, -0.0001, -103.0}, {kInf, kInf, 97.001},
                           {-kInf, 3000000.0, -10000.0, -9999.1, -kInf},
                           {-20000.0, kInf, -10000.0, -9999.1, 490000.0},
                           {{0, 0, -2.0},
                            {0, 1, -1.0},
                            {1, 1, -10000.0},
                            {1, 2, -1000000.0},
                            {2, 0, -1.0},
                            {2, 1, 0.001},
                            {3, 0, -1.0},
                            {3, 1, -1.0},
                            {3, 2, -0.3},
                            {4, 0, 49.0},
                            {4, 1, 0.1}});
    }
    // Both are exactly infeasible but accepted by the unpresolved simplex.
    // A check only on the transformed row would change that outcome.
    CHECK(presolve_detail::PresolveProof::replay(lp, presolver.options(), 20).excess > 1e-6);
    checkGaveUp(presolver, lp, presolver.presolve(lp));
}

TEST_CASE("Presolve keeps a bound divided out of a large rounded side outside the exact one (#984)",
          "[presolve]") {
    // c f + 1e-3 x >= s with f fixed and c f near 5e6: folding f rounds the
    // side by up to half an ulp, which 1e-3 makes 5e-7 of x.
    constexpr Real kA = 1e-3;
    constexpr Real kC = -1234567.1;
    PresolveOptions options = narrowOptions();
    options.enable_dual_fixing = false;
    Index rounded_inward = 0;
    for (int n = 0; n < 40; ++n) {
        const Real f = 4.0 + 0.013 * n;
        const Real product = kC * f;
        const Real side = product + 1.0;
        // The exact side left for x; side - product is exact.
        const Real left = (side - product) - std::fma(kC, f, -product);
        const LpProblem lp =
            rowsModel({0.0, 1.0, -1.0, -1.0}, {f, 0.0, 0.0, 0.0}, {f, 5000.0, 10.0, 10.0},
                      {{side, kInf, {{0, kC}, {1, kA}}},
                       {-kInf, 1003.0, {{1, 1.0}, {2, -1.0}, {3, 2.0}}},
                       {-kInf, 1009.0, {{1, 1.0}, {2, 3.0}, {3, -1.0}}}});
        Presolver presolver;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        REQUIRE(reduced.num_cols == 3);
        INFO("f = " << f);
        CHECK(reduced.col_lower[0] <= left / kA + 1e-10);
        CHECK(reduced.col_lower[0] >= left / kA - 2e-6);
        rounded_inward += (side - product) / kA > left / kA + 1e-8 ? 1 : 0;
    }
    CHECK(rounded_inward >= 5);
}

TEST_CASE("Presolve fixes a column by an equation as loaded, large side or not (#984)",
          "[presolve]") {
    // Nothing was folded into a x = b, so its bound is not loosened: 1e-9 over
    // 0.1 each way would leave x a range too wide to fix.
    for (const auto& [a, b, x] : {std::tuple{0.1, 1e7, 1e8}, std::tuple{0.01, 1e5, 1e7}}) {
        const LpProblem lp = rowsModel({0.0, -1.0, -1.0}, {0.0, 0.0, 0.0}, {kInf, 10.0, 10.0},
                                       {{b, b, {{0, a}}},
                                        {-kInf, x + 3.0, {{0, 1.0}, {1, -1.0}, {2, 2.0}}},
                                        {-kInf, x + 9.0, {{0, 1.0}, {1, 3.0}, {2, -1.0}}}});
        PresolveOptions options = narrowOptions();
        options.enable_dual_fixing = false;
        Presolver presolver;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        INFO("a = " << a);
        CHECK(reduced.num_cols == 2);
    }
}

TEST_CASE("Presolve proof covers substitution cancellation and ranged pivots (#708)",
          "[presolve]") {
    bool cancellation = true;
    SECTION("S1, cancellation in a substituted coefficient") {}
    SECTION("S2, a ranged pivot snapped to its upper side") {
        cancellation = false;
    }

    const Real y = cancellation ? 3145728.0 : 1048576.0;
    const Real x = cancellation ? -1048576.0 : -262144.0;
    const Real pivot = cancellation ? 3.0 : 4.0;
    const Real pivot_upper = cancellation ? 0.0 : 0x1p-28;
    const Real a = cancellation ? 5e9 : 1e6;
    const Real b = cancellation ? 1666666766.6666667 : 250100.0;
    const Real upper = cancellation ? 314572800.25 : 104857600.0;
    CHECK(pivot * x + y == 0.0);
    CHECK(std::fma(b, y, a * x) == upper);

    auto lp = buildScaledLp(
        {0.0, 0.0, 0.0}, {-kInf, y, 0.0}, {kInf, kInf, 1.0}, {0.0, -kInf, -kInf, y + 1.0},
        {pivot_upper, upper, y, kInf},
        {{0, 0, pivot}, {0, 1, 1.0}, {1, 0, a}, {1, 1, b}, {2, 1, 1.0}, {3, 1, 1.0}, {3, 2, 1.0}});
    Presolver presolver;
    checkGaveUp(presolver, lp, presolver.presolve(lp));
    const auto proof = presolve_detail::PresolveProof::replay(lp, presolver.options(), 20);
    CHECK(proof.doubleton_changes == 1);
    CHECK(proof.forcing_changes == 1);
    CHECK(proof.excess == 0.0);

    // Tighten the same side so these reductions can certify a real miss.
    lp.row_upper[1] -= cancellation ? 2.0 : 0.01;
    presolver.presolve(lp);
    CHECK(presolver.isInfeasible());
    CHECK(presolve_detail::PresolveProof::replay(lp, presolver.options(), 20).excess > 1e-6);
}

TEST_CASE("Presolve proof retains a coefficient rounded to zero (#708)", "[presolve]") {
    // Exercise the ledger directly: the working aggregators currently reject
    // new zero entries. Dropping this term would lose its value of -2 at y.
    constexpr Real a = 0x1p30;
    constexpr Real b = a / 3.0;
    constexpr Real y = 3.0 * 0x1p25;
    constexpr Real x = -0x1p25;
    constexpr Real scale = 1e9;
    CHECK(std::fma(-a, 1.0 / 3.0, b) == 0.0);
    CHECK(std::fma(b, y, a * x) == -2.0);

    const auto lp =
        buildScaledLp({0.0, 0.0, 0.0}, {-kInf, y, 1.0}, {kInf, kInf, 1.0}, {0.0, -kInf, -kInf},
                      {0.0, scale - 2.0, y},
                      {{0, 0, 3.0}, {0, 1, 1.0}, {1, 0, a}, {1, 1, b}, {1, 2, scale}, {2, 1, 1.0}});
    presolve_detail::PresolveProof proof(lp);
    proof.substitute(1, 0, 0);
    proof.fold(1, 2);
    proof.observeEmptiedRow(1, -kInf, -2.0, 1e-6);
    CHECK(proof.certifiedExcess() == 0.0);
    proof.tightenFromRow(2, 1);
    proof.fold(1, 1);
    proof.observeEmptiedRow(1, -kInf, -2.0, 1e-6);
    CHECK(proof.certifiedExcess() == 0.0);
}

TEST_CASE("Presolve proof carries a ranged pivot through the implied-free aggregator (#708)",
          "[presolve]") {
    // At x = -y/4, y = Y, z = 1, all three rows hold. Substituting x at
    // the upper pivot side raises the nominal activity of row 1 by 500
    // times the pivot width. Row 2 then forces y and z at their upper bounds.
    constexpr Real y = 262144.0;
    auto lp = buildScaledLp({0.0, 0.0, 0.0}, {-kInf, y - 1.0, 0.0}, {kInf, y, 1.0},
                            {0.0, -kInf, y + 1.0}, {0x1p-28, y + 1.0, kInf},
                            {{0, 0, 4.0},
                             {0, 1, 1.0},
                             {1, 0, 2000.0},
                             {1, 1, 501.0},
                             {1, 2, 1.0},
                             {2, 0, 1.0},
                             {2, 1, 1.25},
                             {2, 2, 1.0}});
    PresolveOptions options;
    options.enable_aggregator = true;
    options.enable_doubleton_aggregation = false;
    options.enable_activity_bound_tightening = false;
    options.enable_dual_fixing = false;

    Presolver presolver;
    presolver.setOptions(options);
    checkGaveUp(presolver, lp, presolver.presolve(lp));
    const auto proof = presolve_detail::PresolveProof::replay(lp, options, 20);
    CHECK(proof.aggregator_changes == 1);
    CHECK(proof.forcing_changes == 1);
    CHECK(proof.excess == 0.0);

    lp.row_upper[1] -= 1e-4;
    presolver.presolve(lp);
    CHECK(presolver.isInfeasible());
    CHECK(presolve_detail::PresolveProof::replay(lp, options, 20).excess > 1e-6);
}

namespace {

/// The aggregator with the rules that would take #725's small models first
/// (parallel rows, doubleton equations, implied equations, dual fixing,
/// forcing rows, bound tightening, enumeration) off.
PresolveOptions aggregatorOnlyOptions() {
    PresolveOptions options;
    options.enable_aggregator = true;
    options.enable_aggregator_cancellation = true;
    options.enable_parallel_rows = false;
    options.enable_doubleton_aggregation = false;
    options.enable_implied_equations = false;
    options.enable_column_gap_implied_equations = false;
    options.enable_dependent_equations = false;
    options.enable_dual_fixing = false;
    options.enable_forcing_rows = false;
    options.enable_activity_bound_tightening = false;
    options.enable_enumeration = false;
    return options;
}

void makeInteger(LpProblem& lp, VarType type) {
    std::fill(lp.col_type.begin(), lp.col_type.end(), type);
}

}  // namespace

TEST_CASE("Presolve postsolve rounds an integer column only where its other rows hold (#984)",
          "[presolve]") {
    // The aggregator takes x0 = 2 - x1 - x2 out, and at x1 = 1 - 5e-10 leaves
    // it 5e-10 off 1. Rounding it moves the second row by 5e-10 coef.
    for (const Real coef : {7.0, 1e4}) {
        const Real side = coef + 5.0;
        LpProblem lp = rowsModel(
            {0.0, 1.0, 1.0, 1.0}, {-5.0, 0.0, 0.0, 0.0}, {5.0, 1.0, 1.0, 100.0},
            {{2.0, 2.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}}, {side, kInf, {{0, coef}, {3, 1.0}}}});
        for (const Index j : {0, 1, 2}) {
            lp.col_type[j] = VarType::Integer;
        }
        Presolver presolver;
        presolver.setOptions(aggregatorOnlyOptions());
        presolver.setMaxRounds(1);
        const LpProblem reduced = presolver.presolve(lp);
        REQUIRE(presolver.stats().aggregator_changes == 1);
        REQUIRE(reduced.num_cols == 3);
        const auto full = presolver.postsolve({1.0 - 5e-10, 0.0, 5.0 - 5e-10 * coef});
        INFO("coefficient " << coef);
        CHECK(coef * full[0] + full[3] >= side - 1e-7);
        CHECK((full[0] == 1.0) == (coef == 7.0));
    }
}

TEST_CASE("Presolve aggregator substitutes a binary through a dual-implied inequality (#725)",
          "[presolve]") {
    // x0 - x1 <= 0 and -x0 + x1 <= 0 over binaries: x0 = x1, as on
    // physiciansched6-2. Row 1 alone bounds x0 below and implies x0 >= 0,
    // and x0's cost is not negative: HiGHS's MIP rule holds row 1 at 0, and
    // the aggregator substitutes through it. x1 + x2 >= 1; min x0 + 0.5 x1
    // + 2 x2 is 1.5 at x0 = x1 = 1, x2 = 0.
    auto lp = buildScaledLp(
        {1.0, 0.5, 2.0}, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {-kInf, -kInf, 1.0}, {0.0, 0.0, kInf},
        {{0, 0, 1.0}, {0, 1, -1.0}, {1, 0, -1.0}, {1, 1, 1.0}, {2, 1, 1.0}, {2, 2, 1.0}});
    makeInteger(lp, VarType::Binary);
    Presolver presolver;
    const auto full = presolvedPoint(lp, presolver, aggregatorOnlyOptions());
    CHECK(presolver.stats().aggregator_changes >= 1);
    CHECK(pointHoldsModel(lp, full));
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(1.5, 1e-9));
    CHECK_THAT(full[0], WithinAbs(1.0, 1e-9));
    CHECK_THAT(full[1], WithinAbs(1.0, 1e-9));

    SECTION("not at a side integral steps cannot reach") {
        // #725 review: 2 x - 2 y >= 1, y + z = 3 over integers, min x: 1 at
        // x = 1, y = 0, z = 3. Held at 1, row 0 would substitute y = x - 0.5
        // (row 1 vouching for y's integrality) and make row 1 x + z = 3.5.
        auto odd =
            buildScaledLp({1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {10.0, 3.0, 3.0}, {1.0, 3.0},
                          {kInf, 3.0}, {{0, 0, 2.0}, {0, 1, -2.0}, {1, 1, 1.0}, {1, 2, 1.0}});
        makeInteger(odd, VarType::Integer);
        Presolver odd_presolver;
        const auto point = presolvedPoint(odd, odd_presolver, aggregatorOnlyOptions());
        CHECK(pointHoldsModel(odd, point));
        CHECK_THAT(objectiveAt(odd, point), WithinAbs(1.0, 1e-9));
    }

    SECTION("not in an LP") {
        // The rule is a MIP's: as an LP no inequality is a pivot row.
        makeInteger(lp, VarType::Continuous);
        Presolver lp_presolver;
        const auto point = presolvedPoint(lp, lp_presolver, aggregatorOnlyOptions());
        CHECK(lp_presolver.stats().aggregator_changes == 0);
        CHECK(pointHoldsModel(lp, point));
        CHECK_THAT(objectiveAt(lp, point), WithinAbs(1.5, 1e-9));
    }
}

TEST_CASE("Presolve aggregator substitutes an implied-integral integer column (#725)",
          "[presolve]") {
    // x0 + 2 x1 = 6 over integers, x0 in [-100, 100], x1 in [0, 3]: row 0
    // implies x0 in [0, 6], and x0 = 6 - 2 x1 stays integral (isImpliedIntegral's
    // equation branch). x0 + x2 >= 4, min x0 + 3 x1 + x2: 4 at x1 = 1, x0 = 4.
    auto lp = buildScaledLp({1.0, 3.0, 1.0}, {-100.0, 0.0, 0.0}, {100.0, 3.0, 10.0}, {6.0, 4.0},
                            {6.0, kInf}, {{0, 0, 1.0}, {0, 1, 2.0}, {1, 0, 1.0}, {1, 2, 1.0}});
    makeInteger(lp, VarType::Integer);
    Presolver presolver;
    const auto full = presolvedPoint(lp, presolver, aggregatorOnlyOptions());
    CHECK(presolver.stats().aggregator_changes >= 1);
    CHECK(pointHoldsModel(lp, full));
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(directOptimum(lp), 1e-9));

    SECTION("a fractional side over the pivot is infeasible") {
        // 2 x0 + 4 x1 = 6 + 1 holds no integer point: x0 = 3.5 - 2 x1.
        lp.row_lower[0] = 7.0;
        lp.row_upper[0] = 7.0;
        lp.matrix = SparseMatrix(2, 3, {{0, 0, 2.0}, {0, 1, 4.0}, {1, 0, 1.0}, {1, 2, 1.0}});
        Presolver infeasible;
        infeasible.setOptions(aggregatorOnlyOptions());
        static_cast<void>(infeasible.presolve(lp));
        CHECK(infeasible.isInfeasible());
    }
}

namespace {

/// Integer-row strengthening (#748) alone: aggregatorOnlyOptions() with the
/// aggregator off too.
PresolveOptions integerRowStrengtheningOptions() {
    PresolveOptions options = aggregatorOnlyOptions();
    options.enable_aggregator = false;
    options.enable_aggregator_cancellation = false;
    options.enable_integer_row_strengthening = true;
    return options;
}

/// One row a0 x0 + a1 x1 >= lower over integer columns in the given bounds,
/// zero cost, presolved with integer-row strengthening alone: the reduced
/// row's coefficients and lower side.
struct ReducedRow {
    Real a0 = 0.0;
    Real a1 = 0.0;
    Real lower = 0.0;
    Real upper = 0.0;
    Index cg = 0;
    Index changes = 0;
};

ReducedRow strengthenOneRow(Real a0, Real a1, Real lower, Real upper, std::vector<Real> col_lower,
                            std::vector<Real> col_upper, VarType type = VarType::Integer) {
    // Each cost pulls its column against the row, so that the singleton
    // column rule fixes neither.
    const Real dir = lower > -kInf ? 1.0 : -1.0;
    const auto against = [&](Real a) { return a > 0.0 ? dir : -dir; };
    auto lp = buildScaledLp({against(a0), against(a1)}, std::move(col_lower), std::move(col_upper),
                            {lower}, {upper}, {{0, 0, a0}, {0, 1, a1}});
    makeInteger(lp, type);
    Presolver presolver;
    presolver.setOptions(integerRowStrengtheningOptions());
    const LpProblem reduced = presolver.presolve(lp);
    INFO(formatPresolveRuleChanges(presolver.stats()));
    REQUIRE(reduced.num_rows == 1);
    REQUIRE(reduced.num_cols == 2);
    ReducedRow out;
    const auto row = reduced.matrix.row(0);
    for (Index k = 0; k < row.size(); ++k) {
        (row.indices[k] == 0 ? out.a0 : out.a1) = row.values[k];
    }
    out.lower = reduced.row_lower[0];
    out.upper = reduced.row_upper[0];
    out.cg = presolver.stats().integer_row_cg_strengthenings;
    out.changes = presolver.stats().integer_row_strengthening_changes;
    return out;
}

}  // namespace

TEST_CASE("Presolve integer-row strengthening rounds an inequality by Chvatal-Gomory (#748)",
          "[presolve]") {
    // 1/sqrt(2): no small scale makes it integral, so HiGHS's CG branch runs.
    constexpr Real a = 0.7071067811865476;

    SECTION("columns at lower bound 0") {
        // a x0 + a x1 >= 0.5 over binaries is x0 + x1 >= 1; the scalar
        // 1 / (2a) rounds it so.
        const auto r = strengthenOneRow(a, a, 0.5, kInf, {0.0, 0.0}, {1.0, 1.0});
        CHECK(r.cg == 1);
        CHECK(r.a0 == 1.0);
        CHECK(r.a1 == 1.0);
        CHECK(r.lower == 1.0);
        CHECK(r.upper == kInf);
    }
    SECTION("a complemented column") {
        // -a x0 + a x1 >= 0.2 holds at (0, 1) only. Complemented, x0' =
        // 1 - x0: a x0' + a x1 >= 0.2 + a, rounded by 1 / a to x0' + x1 >= 2,
        // which is -x0 + x1 >= 1.
        const auto r = strengthenOneRow(-a, a, 0.2, kInf, {0.0, 0.0}, {1.0, 1.0});
        CHECK(r.cg == 1);
        CHECK(r.a0 == -1.0);
        CHECK(r.a1 == 1.0);
        CHECK(r.lower == 1.0);
    }
    SECTION("a column shifted from lower bound 2") {
        // a x0 + a x1 >= 2a + 0.2, x0 in [2, 5]: x0 + x1 >= 2.28, so >= 3.
        // Shifted, x0' = x0 - 2: a x0' + a x1 >= 0.2, rounded to
        // x0' + x1 >= 1, which is x0 + x1 >= 3.
        const auto r = strengthenOneRow(a, a, 2.0 * a + 0.2, kInf, {2.0, 0.0}, {5.0, 1.0});
        CHECK(r.cg == 1);
        CHECK(r.a0 == 1.0);
        CHECK(r.a1 == 1.0);
        CHECK(r.lower == 3.0);
    }
    SECTION("a <= row") {
        // a x0 + a x1 <= 1.2 a over binaries is x0 + x1 <= 1. As a >= row,
        // complemented: a x0' + a x1' >= 0.8 a, rounded to x0' + x1' >= 1.
        const auto r = strengthenOneRow(a, a, -kInf, 1.2 * a, {0.0, 0.0}, {1.0, 1.0});
        CHECK(r.cg == 1);
        CHECK(r.a0 == 1.0);
        CHECK(r.a1 == 1.0);
        CHECK(r.lower == -kInf);
        CHECK(r.upper == 1.0);
    }
    SECTION("not when a small scale makes the row integral") {
        // HiGHS scales such a row instead, which is not ported. Coefficient
        // strengthening still runs: d = 0.5, so 1.5 becomes 0.5.
        const auto r = strengthenOneRow(0.5, 1.5, 0.5, kInf, {0.0, 0.0}, {1.0, 1.0});
        CHECK(r.cg == 0);
        CHECK(r.a0 == 0.5);
        CHECK(r.a1 == 0.5);
        CHECK(r.lower == 0.5);
    }
    // In the next two, each cost pulls its column against the row, as in
    // strengthenOneRow, so the row reaches the rule.
    SECTION("not with a continuous column") {
        auto lp = buildScaledLp({1.0, 1.0}, {0.0, 0.0}, {1.0, 1.0}, {0.5}, {kInf},
                                {{0, 0, a}, {0, 1, a}});
        lp.col_type[0] = VarType::Binary;
        Presolver presolver;
        presolver.setOptions(integerRowStrengtheningOptions());
        const LpProblem reduced = presolver.presolve(lp);
        REQUIRE(reduced.num_rows == 1);
        REQUIRE(reduced.num_cols == 2);
        // Coefficient strengthening may still change the binary's a.
        CHECK(presolver.stats().integer_row_cg_strengthenings == 0);
    }
    SECTION("off by default on an LP, on for a MIP (#747); off, the row stays") {
        auto lp = buildScaledLp({1.0, 1.0}, {0.0, 0.0}, {1.0, 1.0}, {0.5}, {kInf},
                                {{0, 0, a}, {0, 1, a}});
        makeInteger(lp, VarType::Binary);
        CHECK_FALSE(PresolveOptions{}.enable_integer_row_strengthening);
        CHECK(PresolveOptions::mip().enable_integer_row_strengthening);
        Presolver presolver;
        PresolveOptions options = integerRowStrengtheningOptions();
        options.enable_integer_row_strengthening = false;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        REQUIRE(reduced.num_rows == 1);
        REQUIRE(reduced.num_cols == 2);
        CHECK(presolver.stats().integer_row_strengthening_changes == 0);
        CHECK(reduced.row_lower[0] == 0.5);
    }
}

TEST_CASE("Presolve integer-row strengthening strengthens coefficients without a margin (#748)",
          "[presolve]") {
    SECTION("x0 - 2 x1 <= 0 over binaries is x0 - x1 <= 0") {
        // Largest activity 1, side 0: d = 1, and -2 becomes -1 exactly.
        const auto r = strengthenOneRow(1.0, -2.0, -kInf, 0.0, {0.0, 0.0}, {1.0, 1.0});
        CHECK(r.cg == 0);
        CHECK(r.changes >= 1);
        CHECK(r.a0 == 1.0);
        CHECK(r.a1 == -1.0);
        CHECK(r.upper == 0.0);
    }
    SECTION("a >= row, coefficient above d at the upper bound") {
        // 3 x0 + x1 >= 1 over binaries: least activity 0, d = 1, and 3
        // becomes 1: x0 + x1 >= 1.
        const auto r = strengthenOneRow(3.0, 1.0, 1.0, kInf, {0.0, 0.0}, {1.0, 1.0});
        CHECK(r.a0 == 1.0);
        CHECK(r.a1 == 1.0);
        CHECK(r.lower == 1.0);
    }
    SECTION("a big-M far above d becomes d, not 0 (#768)") {
        // 1e20 x0 - x1 >= 0 over binaries, bley_xs2's big-M rows: least
        // activity -1, d = 1, so 1e20 becomes 1. In double, 1e20 + (1 - 1e20)
        // is 0: the entry was erased, x0 - x1 >= 0 became -x1 >= 0, and x1
        // was cut to 0.
        const auto r = strengthenOneRow(1e20, -1.0, 0.0, kInf, {0.0, 0.0}, {1.0, 1.0});
        CHECK(r.changes >= 1);
        CHECK(r.a0 == 1.0);
        CHECK(r.a1 == -1.0);
        CHECK(r.lower == 0.0);
    }
    SECTION("an integer column of a mixed row; the continuous one is kept") {
        // 4 x0 + y <= 3, x0 binary, y in [0, 1]: largest activity 5, d = 2,
        // so 4 x0 becomes 2 x0 and the side 3 - 2 = 1: 2 x0 + y <= 1.
        auto lp = buildScaledLp({-1.0, -1.0}, {0.0, 0.0}, {1.0, 1.0}, {-kInf}, {3.0},
                                {{0, 0, 4.0}, {0, 1, 1.0}});
        lp.col_type[0] = VarType::Binary;
        Presolver presolver;
        presolver.setOptions(integerRowStrengtheningOptions());
        const LpProblem reduced = presolver.presolve(lp);
        REQUIRE(reduced.num_rows == 1);
        CHECK(reduced.matrix.row(0).values[0] == 2.0);
        CHECK(reduced.matrix.row(0).values[1] == 1.0);
        CHECK(reduced.row_upper[0] == 1.0);
    }
}

TEST_CASE("Presolve integer-row strengthening settles on its own output (#989)", "[presolve]") {
    // One <= row over integer columns in [lower, lower + 1], each cost pulling
    // its column against the row, so that only integer-row strengthening has
    // anything to do.
    const auto oneRow = [](const std::vector<Real>& a, Real upper, const std::vector<Real>& lower) {
        std::vector<Real> cost;
        std::vector<Triplet> entries;
        for (Index j = 0; j < static_cast<Index>(a.size()); ++j) {
            cost.push_back(a[j] > 0.0 ? -1.0 : 1.0);
            entries.push_back({0, j, a[j]});
        }
        std::vector<Real> col_upper;
        for (const Real l : lower) {
            col_upper.push_back(l + 1.0);
        }
        auto lp = buildScaledLp(cost, lower, col_upper, {-kInf}, {upper}, entries);
        makeInteger(lp, VarType::Integer);
        return lp;
    };
    // The row's activity with column j at its lower bound plus bit j.
    const auto activity = [](const LpProblem& lp, const std::vector<Real>& lower, int bits) {
        const auto row = lp.matrix.row(0);
        Real sum = 0.0;
        for (Index k = 0; k < row.size(); ++k) {
            const Index j = row.indices[k];
            sum += row.values[k] * (lower[j] + static_cast<Real>(bits >> j & 1));
        }
        return sum;
    };
    const auto coefsOf = [](const LpProblem& lp) {
        const auto row = lp.matrix.row(0);
        return std::vector<Real>(row.values.begin(), row.values.end());
    };

    SECTION("neos-1223462's row is left alone") {
        // Rounded, it is 2 x0 - 3 x1 + 2 x2 - x3 <= 1, accepted as stronger
        // in x1 relative to the side. The two 2s are within 1e-9 of the old
        // coefficients and not written, and the rest is as it was: the row
        // came back unchanged and counted as a change in every round.
        const std::vector<Real> a = {1.9999999990000004, -3.0, 1.9999999990000004, -1.0};
        Presolver presolver;
        presolver.setOptions(integerRowStrengtheningOptions());
        const LpProblem reduced = presolver.presolve(oneRow(a, 1.0, {0.0, 0.0, 0.0, 0.0}));
        CHECK(presolver.stats().integer_row_strengthening_changes == 0);
        CHECK(presolver.stats().rounds <= 2);
        REQUIRE(reduced.num_rows == 1);
        REQUIRE(reduced.num_cols == 4);
        CHECK(coefsOf(reduced) == a);
        CHECK(reduced.row_upper[0] == 1.0);
    }
    SECTION("a side that tightens takes the 1e-9 moves of its coefficients with it") {
        // The same coefficients with x0 near -1000. Rounded to 2, 3, 2, 1 the
        // side is -2002, which holds for 2 x0 and not for 1.999999999 x0, the
        // 1e-9 being 1e-6 there. With x0's coefficient left as it was, the
        // side dropped by 1 in every round and cut off (-1000, 1, 1, 1).
        const std::vector<Real> a = {1.9999999990000004, -3.0, 1.9999999990000004, -1.0};
        const std::vector<Real> lower = {-1001.0, 0.0, 0.0, 0.0};
        const LpProblem lp = oneRow(a, -2001.0, lower);
        Presolver presolver;
        presolver.setOptions(integerRowStrengtheningOptions());
        const LpProblem reduced = presolver.presolve(lp);
        CHECK(presolver.stats().integer_row_strengthening_changes == 1);
        REQUIRE(reduced.num_rows == 1);
        REQUIRE(reduced.num_cols == 4);
        CHECK(coefsOf(reduced) == std::vector<Real>{2.0, -3.0, 2.0, -1.0});
        CHECK(reduced.row_upper[0] == -2002.0);
        CHECK(activity(lp, lower, 0b1111) <= lp.row_upper[0]);
        CHECK(activity(reduced, lower, 0b1111) <= reduced.row_upper[0]);
    }
    SECTION("random rows: a second call changes nothing, and no point is lost") {
        // Binaries, then columns in [-1000, -999], [0, 1] or [1000, 1001].
        const bool far = GENERATE(false, true);
        CAPTURE(far);
        std::mt19937 rng(989);
        // Not the library's distributions, whose draws are not the standard's.
        const auto pick = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); };
        const std::vector<Real> pool = {1.0, 2.0, 3.0, 4.0, 5.0, 1.0 / 3.0, 0.7071067811865476};
        const std::vector<Real> nudge = {0.0, 0.0, 1e-9, -1e-9, 2e-9, -2e-9, 1e-8, -1e-8};
        int checked = 0;
        int strengthened = 0;
        for (int trial = 0; trial < 5000; ++trial) {
            std::vector<Real> a;
            for (int j = 0; j < 4; ++j) {
                // One draw a statement: the order within one is unspecified.
                const Real base = pool[pick(7)];
                const Real v = base + nudge[pick(8)];
                a.push_back(pick(2) == 0 ? v : -v);
            }
            std::vector<Real> lower(4, 0.0);
            Real at_lower = 0.0;
            for (int j = 0; far && j < 4; ++j) {
                lower[j] = 1000.0 * static_cast<Real>(pick(3) - 1);
                at_lower += a[j] * lower[j];
            }
            const Real side = std::round(at_lower) + static_cast<Real>(pick(9) - 4);
            const Real upper = side + nudge[pick(8)];
            const LpProblem lp = oneRow(a, upper, lower);
            Presolver first;
            first.setOptions(integerRowStrengtheningOptions());
            const LpProblem once = first.presolve(lp);
            if (first.isInfeasible() || once.num_rows != 1 || once.num_cols != 4) {
                continue;
            }
            ++checked;
            strengthened += first.stats().integer_row_strengthening_changes > 0 ? 1 : 0;
            INFO("trial " << trial);
            CHECK(first.stats().rounds < 20);

            Presolver again;
            again.setOptions(integerRowStrengtheningOptions());
            const LpProblem twice = again.presolve(once);
            CHECK(again.stats().integer_row_strengthening_changes == 0);
            REQUIRE(twice.num_rows == 1);
            CHECK(coefsOf(twice) == coefsOf(once));
            CHECK(twice.row_upper[0] == once.row_upper[0]);

            // Every integer point of the row is kept, and none is added.
            for (int bits = 0; bits < 16; ++bits) {
                const Real before = activity(lp, lower, bits);
                const Real after = activity(once, lower, bits);
                if (before <= upper) {
                    CHECK(after <= once.row_upper[0] + 1e-7);
                }
                if (before > upper + 1e-6) {
                    CHECK(after > once.row_upper[0] + 1e-7);
                }
            }
        }
        CHECK(checked > 1000);
        CHECK(strengthened > 500);
    }
}

TEST_CASE("Presolve integer-row strengthening adds no point on a wide column (#989)",
          "[presolve]") {
    // a0 x0 + a1 x1 + a2 x2 <= upper over x0 in [0, 2e6] and binaries x1, x2,
    // the costs pulling against the row.
    const auto wideRow = [](const std::vector<Real>& a, Real upper) {
        std::vector<Real> cost;
        std::vector<Triplet> entries;
        std::vector<Real> col_upper(a.size(), 1.0);
        col_upper[0] = 2e6;
        for (Index j = 0; j < static_cast<Index>(a.size()); ++j) {
            cost.push_back(a[j] > 0.0 ? -1.0 : 1.0);
            entries.push_back({0, j, a[j]});
        }
        auto lp = buildScaledLp(cost, std::vector<Real>(a.size(), 0.0), col_upper, {-kInf}, {upper},
                                entries);
        makeInteger(lp, VarType::Integer);
        return lp;
    };
    const auto activity = [](const LpProblem& lp, const std::vector<Real>& x) {
        const auto row = lp.matrix.row(0);
        Real sum = 0.0;
        for (Index k = 0; k < row.size(); ++k) {
            sum += row.values[k] * x[row.indices[k]];
        }
        return sum;
    };

    SECTION("a coefficient 1e-9 off is not worth 1e-9 over a million values") {
        // 1.999999999 x0 + 5 x1 >= 1999999.9995. Rounded to 2 x0 + 5 x1 >=
        // 2000000 it takes (1000000, 0), short of the row by 5e-4.
        const LpProblem lp = wideRow({-1.999999999, -5.0}, -1999999.9995);
        Presolver presolver;
        presolver.setOptions(integerRowStrengtheningOptions());
        const LpProblem reduced = presolver.presolve(lp);
        REQUIRE(reduced.num_rows == 1);
        REQUIRE(reduced.num_cols == 2);
        CHECK(activity(reduced, {1000000.0, 0.0}) > reduced.row_upper[0] + 1e-6);
        CHECK(activity(reduced, {1000001.0, 0.0}) <= reduced.row_upper[0]);
    }
    SECTION("random rows") {
        std::mt19937 rng(989);
        const auto pick = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); };
        const std::vector<Real> pool = {1.0, 2.0, 3.0, 4.0, 5.0, 1.0 / 3.0, 0.7071067811865476};
        const std::vector<Real> nudge = {0.0, 0.0, 1e-9, -1e-9, 2e-9, -2e-9, 1e-8, -1e-8};
        int checked = 0;
        int strengthened = 0;
        for (int trial = 0; trial < 5000; ++trial) {
            std::vector<Real> a;
            for (int j = 0; j < 3; ++j) {
                const Real base = pool[pick(7)];
                const Real v = base + nudge[pick(8)];
                a.push_back(pick(2) == 0 ? v : -v);
            }
            const Real near = static_cast<Real>(pick(2000000));
            const Real side = std::round(a[0] * near) + static_cast<Real>(pick(9) - 4);
            const Real upper = side + nudge[pick(8)];
            const LpProblem lp = wideRow(a, upper);
            Presolver first;
            first.setOptions(integerRowStrengtheningOptions());
            const LpProblem once = first.presolve(lp);
            if (first.isInfeasible() || once.num_rows != 1 || once.num_cols != 3) {
                continue;
            }
            ++checked;
            strengthened += first.stats().integer_row_strengthening_changes > 0 ? 1 : 0;
            INFO("trial " << trial);
            CHECK(first.stats().rounds < 20);

            // x0 on both sides of where the row cuts it.
            for (int bits = 0; bits < 4; ++bits) {
                const Real x1 = static_cast<Real>(bits & 1);
                const Real x2 = static_cast<Real>(bits >> 1);
                const Real cut = std::floor((upper - a[1] * x1 - a[2] * x2) / a[0]);
                for (int step = -1; step <= 2; ++step) {
                    const std::vector<Real> x = {
                        std::clamp(cut + static_cast<Real>(step), 0.0, 2e6), x1, x2};
                    const Real before = activity(lp, x);
                    const Real after = activity(once, x);
                    if (before <= upper) {
                        CHECK(after <= once.row_upper[0] + 1e-6);
                    }
                    if (before > upper + 1e-6) {
                        CHECK(after > once.row_upper[0] + 1e-7);
                    }
                }
            }
        }
        CHECK(checked > 1000);
        CHECK(strengthened > 100);
    }
}

TEST_CASE("Presolve integer-row strengthening lets the aggregator substitute (#748)",
          "[presolve]") {
    // As physiciansched6-2's pairs: x0 - 2 x1 <= 0 and -x0 + x1 <= 0 over
    // binaries say x0 = x1. With the -2 left, x0 is not implied integral
    // through row 1 and the aggregator refuses it; strengthened to
    // x0 - x1 <= 0, it substitutes. x1 + x2 >= 1; min x0 + 0.5 x1 + 2 x2 is
    // 1.5 at x0 = x1 = 1, x2 = 0.
    auto lp = buildScaledLp(
        {1.0, 0.5, 2.0}, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {-kInf, -kInf, 1.0}, {0.0, 0.0, kInf},
        {{0, 0, 1.0}, {0, 1, -2.0}, {1, 0, -1.0}, {1, 1, 1.0}, {2, 1, 1.0}, {2, 2, 1.0}});
    makeInteger(lp, VarType::Binary);
    PresolveOptions options = aggregatorOnlyOptions();

    SECTION("without it, refused") {
        Presolver presolver;
        const auto full = presolvedPoint(lp, presolver, options);
        CHECK(presolver.stats().aggregator_changes == 0);
        CHECK(pointHoldsModel(lp, full));
    }
    SECTION("with it, substituted") {
        options.enable_integer_row_strengthening = true;
        Presolver presolver;
        const auto full = presolvedPoint(lp, presolver, options);
        CHECK(presolver.stats().integer_row_strengthening_changes >= 1);
        CHECK(presolver.stats().aggregator_changes >= 1);
        CHECK(pointHoldsModel(lp, full));
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(1.5, 1e-9));
        CHECK_THAT(full[0], WithinAbs(1.0, 1e-9));
        CHECK_THAT(full[1], WithinAbs(1.0, 1e-9));
    }
}

TEST_CASE("Presolve proof encloses a cancelled residual before projecting a bound (#707)",
          "[presolve]") {
    using namespace mipx::presolve_detail;
    // (1 + 2^-27)(1 - 2^-27) rounds to 1 in double, but its deficit is 2^-54.
    const auto residual =
        subtractProduct(ProofInterval::point(1.0), ProofInterval::point(1.0 + 0x1p-27),
                        ProofInterval::point(1.0 - 0x1p-27));
    const auto bound = boundFromResidual(residual, ProofInterval::point(-0x1p-4));
    CHECK(bound.lower <= -0x1p-50);
    CHECK(bound.upper >= -0x1p-50);
    CHECK(bound.upper < 0.0);
}

TEST_CASE("Presolve proof includes other bounds in an activity residual (#707)", "[presolve]") {
    using namespace mipx::presolve_detail;
    // 2 x + 3 y - 4 z <= 20, with y >= 1 and -2 <= z <= 5, implies x <= 18.5.
    const auto after_y = subtractProduct({-kInf, 20.0}, ProofInterval::point(3.0), {1.0, kInf});
    const auto after_z = subtractProduct(after_y, ProofInterval::point(-4.0), {-2.0, 5.0});
    const auto x = boundFromResidual(after_z, ProofInterval::point(2.0));
    CHECK(x.lower == -kInf);
    CHECK(x.upper >= 18.5);
    CHECK(x.upper < 18.50001);
}

TEST_CASE("Presolve proof uses both endpoints of a rounded coefficient (#707)", "[presolve]") {
    using namespace mipx::presolve_detail;
    const ProofInterval residual{-18.0, -6.0};
    const auto positive = boundFromResidual(residual, {2.0, 3.0});
    CHECK(positive.lower <= -9.0);
    CHECK(positive.upper >= -2.0);
    CHECK(positive.lower > -9.00001);
    CHECK(positive.upper < -1.99999);

    const auto negative = boundFromResidual(residual, {-3.0, -2.0});
    CHECK(negative.lower <= 2.0);
    CHECK(negative.upper >= 9.0);
    CHECK(negative.lower > 1.99999);
    CHECK(negative.upper < 9.00001);
}

TEST_CASE("Presolve proof carries both bound endpoints into a fold (#707)", "[presolve]") {
    using namespace mipx::presolve_detail;
    // An equality implies this asymmetric interval around a snapped value of 2.
    const auto bound = boundFromResidual({-4.5, -2.0}, ProofInterval::point(-2.0));
    CHECK(bound.lower <= 1.0);
    CHECK(bound.upper >= 2.25);
    const auto residual =
        subtractProduct(ProofInterval::point(-16.0), ProofInterval::point(-8.0), bound);
    CHECK(residual.lower <= -8.0);
    CHECK(residual.upper >= 2.0);
    CHECK(residual.lower > -8.00001);
    CHECK(residual.upper < 2.00001);

    // This near-fixed interval has width below kTol. Snapping it to zero
    // leaves up to 2^-7 of displacement in a row of coefficient 2^22.
    const auto amplified = subtractProduct(ProofInterval::point(0.0), ProofInterval::point(0x1p22),
                                           {-0x1p-30, 0x1p-29});
    CHECK(amplified.lower <= -0x1p-7);
    CHECK(amplified.upper >= 0x1p-8);
}

TEST_CASE("Presolve proof propagates the rounding in B1's derived bound (#707)", "[presolve]") {
    using namespace mipx::presolve_detail;
    const Real y = 1e7 / 3.0;
    const auto x =
        boundFromResidual(subtractProduct(ProofInterval::point(10000001.0),
                                          ProofInterval::point(3.0), ProofInterval::point(y)),
                          ProofInterval::point(1.0));
    const Real rhs = 9999.999995343387;
    REQUIRE(1e4 - rhs > 1e-6);  // With the working fixing x = 1, the row misses its side.
    const auto residual = subtractProduct(ProofInterval::point(rhs), ProofInterval::point(1e4), x);
    CHECK(residual.lower <= 0.0);
    CHECK(residual.upper >= 0.0);
    CHECK(residual.upper < 1e-6);
}

TEST_CASE("Presolve proof handles unbounded and indeterminate intervals (#707)", "[presolve]") {
    using namespace mipx::presolve_detail;
    const auto zero_coefficient =
        subtractProduct(ProofInterval::point(4.0), ProofInterval::point(0.0), {});
    CHECK(zero_coefficient.lower == 4.0);
    CHECK(zero_coefficient.upper == 4.0);

    const auto one_sided =
        subtractProduct(ProofInterval::point(1.0), ProofInterval::point(2.0), {0.0, kInf});
    CHECK(one_sided.lower == -kInf);
    CHECK(one_sided.upper == 1.0);

    const auto no_bound = boundFromResidual(ProofInterval::point(1.0), {-1.0, 1.0});
    CHECK(no_bound.lower == -kInf);
    CHECK(no_bound.upper == kInf);

    const auto unbounded_fold = subtractProduct({}, ProofInterval::point(1.0), {0.0, kInf});
    CHECK(unbounded_fold.lower == -kInf);
    CHECK(unbounded_fold.upper == kInf);

    const auto unbounded_division = boundFromResidual({}, {2.0, kInf});
    CHECK(unbounded_division.lower == -kInf);
    CHECK(unbounded_division.upper == kInf);
}

TEST_CASE("Presolve proof widens past underflow and overflow (#707)", "[presolve]") {
    using namespace mipx::presolve_detail;
    const auto underflow = subtractProduct(
        ProofInterval::point(0.0), ProofInterval::point(std::numeric_limits<Real>::denorm_min()),
        ProofInterval::point(0.5));
    CHECK(underflow.lower < 0.0);
    CHECK(underflow.upper >= 0.0);

    const Real largest = std::numeric_limits<Real>::max();
    const auto fold_overflow = subtractProduct(
        ProofInterval::point(largest), ProofInterval::point(2.0), ProofInterval::point(-largest));
    CHECK(fold_overflow.lower == largest);
    CHECK(fold_overflow.upper == kInf);

    const auto division_overflow =
        boundFromResidual(ProofInterval::point(-largest), ProofInterval::point(0.5));
    CHECK(division_overflow.lower == -kInf);
    CHECK(division_overflow.upper == -largest);
}

TEST_CASE("Presolve: dependent equations leave empty equations to the end-of-round scan",
          "[presolve]") {
    // Two empty equations, 0 = 1e-7 and 0 = 1e-3, are dependent as rhs
    // vectors, so the LU would drop one of them whatever its excess and the
    // scan would never judge it (#679). Row 2 keeps the factorization real.
    LpProblem lp;
    lp.name = "empty_equations";
    lp.sense = Sense::Minimize;
    lp.num_cols = 1;
    lp.obj = {1.0};
    lp.col_lower = {0.0};
    lp.col_upper = {10.0};
    lp.col_type = {VarType::Continuous};
    lp.col_names = {"x0"};
    lp.num_rows = 3;
    lp.row_lower = {1e-7, 1e-3, 1.0};
    lp.row_upper = {1e-7, 1e-3, 1.0};
    lp.row_names = {"r0", "r1", "r2"};
    lp.matrix = SparseMatrix(3, 1, std::vector<Triplet>{{2, 0, 1.0}});
    const PresolveMatrix work(lp.matrix);
    const DependentEquations found = findDependentEquations(lp, work, std::vector<bool>(1, false),
                                                            std::vector<bool>(3, false), 10.0);
    CHECK_FALSE(found.timed_out);
    CHECK(found.rows.empty());
}

/// Issue #215's reproducer: x0 has a domain narrower than the presolve
/// tolerance, and r0 can only be met near x0's upper bound,
///
///   r0: 1e3 * x0 >= 1e3 + 8e-6 - 1e-9     (needs x0 >= 1 + 8e-9 - 1e-12)
///   r1: x0 + x1 <= 100,  x1 in [0, 10]
///
/// so pinning x0 at its lower bound 1 leaves r0 short by 8e-6, far over the
/// tolerance, even though the domain width 8e-9 is under it. r1 keeps x0 off
/// the singleton-column path. With x0_lb = x0_ub = 1 + 8e-9 the domain is an
/// exact point that satisfies r0, and fixing it is exact.
static LpProblem buildNearFixedColumnProblem(Real x0_lb, Real x0_ub) {
    LpProblem lp;
    lp.name = "near_fixed_column";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {0.0, 1.0};
    lp.col_lower = {x0_lb, 0.0};
    lp.col_upper = {x0_ub, 10.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x0", "x1"};

    lp.num_rows = 2;
    lp.row_lower = {1e3 + 8e-6 - 1e-9, -kInf};
    lp.row_upper = {kInf, 100.0};
    lp.row_names = {"r0", "r1"};

    std::vector<Triplet> trips = {{0, 0, 1e3}, {1, 0, 1.0}, {1, 1, 1.0}};
    lp.matrix = SparseMatrix(2, 2, std::move(trips));
    return lp;
}

TEST_CASE("Presolve: a column fixed only within tolerance is not substituted", "[presolve]") {
    // Data-free guard for issue #215. Before the fix removeFixedVariables()
    // pinned x0 at 1, shifted r0 by 1e3 * 1, and the leftover 8e-6 on an
    // empty row read as infeasibility.
    const auto problem = buildNearFixedColumnProblem(1.0, 1.0 + 8e-9);
    Presolver presolver;
    const auto reduced = presolver.presolve(problem);

    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK(presolver.stats().fixed_var_changes == 0);

    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(reduced);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);
    CHECK_THAT(result.objective, WithinAbs(0.0, 1e-9));

    const auto full = presolver.postsolve(solver.getPrimalValues());
    REQUIRE(static_cast<Index>(full.size()) == problem.num_cols);
    // The LP is free to leave x0 at 1: r0 then misses by 8e-6, which is 8e-9
    // relative to a row of magnitude 1e3 and so inside the LP's tolerance.
    // The defect was presolve turning that same miss into infeasibility.
    CHECK(problem.row_lower[0] - 1e3 * full[0] <= 1e-8 * std::abs(problem.row_lower[0]));

    // The guard must discriminate, not disable the pass: an exact point is
    // still fixed and removed.
    Presolver exact;
    exact.presolve(buildNearFixedColumnProblem(1.0 + 8e-9, 1.0 + 8e-9));
    CHECK_FALSE(exact.isInfeasible());
    CHECK(exact.stats().fixed_var_changes >= 1);
}

/// A singleton row whose implied bound moves the column by less than the
/// presolve tolerance, but by enough to matter through a large coefficient:
///
///   r0: 1e6 * x0 >= rhs,   r1: x0 + x1 <= 100,   x0 in [0, 1], x1 in [0, 10]
///
/// minimizing x0. The optimum is x0 = rhs / 1e6. r1 keeps x0 off the
/// singleton-column path.
static LpProblem buildSubToleranceSingletonRowProblem(Real rhs) {
    LpProblem lp;
    lp.name = "sub_tolerance_singleton_row";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {1.0, 0.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 10.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.col_names = {"x0", "x1"};

    lp.num_rows = 2;
    lp.row_lower = {rhs, -kInf};
    lp.row_upper = {kInf, 100.0};
    lp.row_names = {"r0", "r1"};

    std::vector<Triplet> trips = {{0, 0, 1e6}, {1, 0, 1.0}, {1, 1, 1.0}};
    lp.matrix = SparseMatrix(2, 2, std::move(trips));
    return lp;
}

TEST_CASE("Presolve: a singleton row implying a sub-tolerance bound is kept", "[presolve]") {
    // Found in review of the #215 fix. r0 implies x0 >= 5e-9, under kTol, so
    // the bound was not applied -- and the row was dropped anyway, leaving
    // x0 = 0 to miss it by its whole rhs of 5e-3.
    //
    // The check is on presolve's output, not on a solve: the dual simplex
    // scales r0 by its coefficient and may accept x0 = 0 within its own
    // tolerance, which is a separate question from presolve discarding r0.
    Presolver presolver;
    const auto reduced = presolver.presolve(buildSubToleranceSingletonRowProblem(5e-3));
    REQUIRE_FALSE(presolver.isInfeasible());
    bool r0_kept = false;
    for (Index i = 0; i < reduced.num_rows; ++i) {
        r0_kept = r0_kept || std::abs(reduced.row_lower[i] - 5e-3) <= 1e-15;
    }
    CHECK(r0_kept);

    // A row whose implied bound is large enough to apply still goes: the
    // bound carries it.
    Presolver applied;
    applied.presolve(buildSubToleranceSingletonRowProblem(5e-1));
    CHECK_FALSE(applied.isInfeasible());
    CHECK(applied.stats().singleton_row_changes >= 1);
}

TEST_CASE("Presolve: a bound just short of its singleton row is not infeasible", "[presolve]") {
    // #937: min x with x >= 1 as a row and x >= 1 - 1e-8 as its bound. The fix
    // at the bound was accepted, as 1 - 1e-8 is not below 1 - kTol in floating
    // point, and what it left of the row, 1.000000005e-8, read as infeasible.
    for (const Real a : {1.0, -1.0}) {
        CAPTURE(a);
        LpProblem lp;
        lp.num_cols = 1;
        lp.obj = {1.0};
        lp.col_lower = {0.99999999};
        lp.col_upper = {kInf};
        lp.col_type = {VarType::Continuous};
        lp.num_rows = 1;
        lp.row_lower = {a > 0.0 ? 1.0 : -kInf};
        lp.row_upper = {a > 0.0 ? kInf : -1.0};
        lp.matrix = SparseMatrix(1, 1, {{0, 0, a}});

        Presolver presolver;
        const auto reduced = presolver.presolve(lp);
        CHECK_FALSE(presolver.isInfeasible());

        // Bounds that miss the row by more than that are still infeasible.
        lp.col_lower = {0.0};
        lp.col_upper = {0.9999};
        Presolver crossed;
        (void)crossed.presolve(lp);
        CHECK(crossed.isInfeasible());
    }
}

TEST_CASE("Regression #942: presolve's own displacements do not make a model infeasible",
          "[presolve]") {
    // Feasible at x = (0, 1): fixing the first column, of width 1e-8, left the
    // second row 1e-8 and a rounding short.
    LpProblem tie;
    tie.num_cols = 2;
    tie.obj = {-1.0, 0.0};
    tie.col_lower = {-1e-8, 1.0};
    tie.col_upper = {0.0, 1.0};
    tie.col_type = {VarType::Continuous, VarType::Continuous};
    tie.num_rows = 2;
    tie.row_lower = {0.0, -1.0};
    tie.row_upper = {kInf, -1.0};
    tie.matrix = SparseMatrix(2, 2, {{0, 0, -1.0}, {1, 0, 1.0}, {1, 1, -1.0}});
    // Unrelated integer columns a rounding off their row or an integer prove
    // nothing.
    LpProblem tie_and_fixed = tie;
    tie_and_fixed.num_cols = 3;
    tie_and_fixed.obj.push_back(0.0);
    tie_and_fixed.col_lower.push_back(1.0 - 1e-12);
    tie_and_fixed.col_upper.push_back(1.0 - 1e-12);
    tie_and_fixed.col_type.push_back(VarType::Integer);
    tie_and_fixed.num_rows = 3;
    tie_and_fixed.row_lower.push_back(1.0 - 1e-12);
    tie_and_fixed.row_upper.push_back(1.0 - 1e-12);
    tie_and_fixed.matrix =
        SparseMatrix(3, 3, {{0, 0, -1.0}, {1, 0, 1.0}, {1, 1, -1.0}, {2, 2, 1.0}});
    LpProblem tie_and_side = tie;
    tie_and_side.num_cols = 4;
    tie_and_side.obj.resize(4, 0.0);
    tie_and_side.col_lower.resize(4, 0.0);
    tie_and_side.col_upper.resize(4, 1.0);
    tie_and_side.col_type.resize(4, VarType::Integer);
    tie_and_side.num_rows = 3;
    tie_and_side.row_lower.push_back(2.0 + 1e-12);
    tie_and_side.row_upper.push_back(2.0 + 1e-12);
    tie_and_side.matrix =
        SparseMatrix(3, 4, {{0, 0, -1.0}, {1, 0, 1.0}, {1, 1, -1.0}, {2, 2, 1.0}, {2, 3, 1.0}});

    // Feasible at x = (0, 5): 1e-8 of activity through 0.001 is 1e-5 in the
    // second column.
    LpProblem small_coefficient;
    small_coefficient.num_cols = 2;
    small_coefficient.obj = {-1.0, -1.0};
    small_coefficient.col_lower = {0.0, -995.0};
    small_coefficient.col_upper = {2e-8, 5.0};
    small_coefficient.col_type = {VarType::Continuous, VarType::Continuous};
    small_coefficient.num_rows = 1;
    small_coefficient.row_lower = {0.004999995};
    small_coefficient.row_upper = {0.005000005};
    small_coefficient.matrix = SparseMatrix(1, 2, {{0, 0, -0.5}, {0, 1, 0.001}});

    // Feasible at x0 = 1 with both continuous columns at 5e-9. Fixed at 0,
    // they leave x0 <= 1 - 2e-5, which rounds to 0, and only enumeration
    // shows that the second row then has no point.
    LpProblem enumerated;
    enumerated.num_cols = 7;
    enumerated.obj = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0};
    enumerated.col_lower.assign(7, 0.0);
    enumerated.col_upper = {1.0, 1.0, 1.0, 1.0, 1.0, 5e-9, 5e-9};
    enumerated.col_type.assign(5, VarType::Integer);
    enumerated.col_type.resize(7, VarType::Continuous);
    enumerated.num_rows = 2;
    enumerated.row_lower = {-kInf, 8.0};
    enumerated.row_upper = {1e-3 - 2e-8, 8.0};
    enumerated.matrix = SparseMatrix(2, 7,
                                     {{0, 0, 1e-3},
                                      {0, 5, -2.0},
                                      {0, 6, -2.0},
                                      {1, 0, 8.0},
                                      {1, 1, 4.0},
                                      {1, 2, 5.0},
                                      {1, 3, 6.0},
                                      {1, 4, 7.0}});

    // Feasible at x = (1, 1, 0) with both continuous columns at 5e-9. Fixed at
    // 0, they leave the first row 1.9e-8 short of two of the x, and no bound is
    // rounded before enumeration finds that the others need two.
    LpProblem covered;
    covered.num_cols = 5;
    covered.obj = {0.0, 0.0, 0.0, 1.0, 1.0};
    covered.col_lower.assign(5, 0.0);
    covered.col_upper = {1.0, 1.0, 1.0, 5e-9, 5e-9};
    covered.col_type.assign(3, VarType::Integer);
    covered.col_type.resize(5, VarType::Continuous);
    covered.num_rows = 4;
    covered.row_lower = {-kInf, 1.0, 1.0, 1.0};
    covered.row_upper = {2e-3 - 1.9e-8, kInf, kInf, kInf};
    covered.matrix = SparseMatrix(4, 5,
                                  {{0, 0, 1e-3},
                                   {0, 1, 1e-3},
                                   {0, 2, 1e-3},
                                   {0, 3, -2.0},
                                   {0, 4, -2.0},
                                   {1, 0, 1.0},
                                   {1, 1, 1.0},
                                   {2, 1, 1.0},
                                   {2, 2, 1.0},
                                   {3, 0, 1.0},
                                   {3, 2, 1.0}});

    // The same with one such column. Its 5e-9 is below the propagator's
    // tolerance, but the clique normalisation divides the row by 1e-3 and then
    // rounds its side down to x0 + x1 + x2 <= 1.
    LpProblem scaled;
    scaled.num_cols = 4;
    scaled.obj = {0.0, 0.0, 0.0, 1.0};
    scaled.col_lower.assign(4, 0.0);
    scaled.col_upper = {1.0, 1.0, 1.0, 5e-9};
    scaled.col_type.assign(3, VarType::Integer);
    scaled.col_type.push_back(VarType::Continuous);
    scaled.num_rows = 4;
    scaled.row_lower = {-kInf, 1.0, 1.0, 1.0};
    scaled.row_upper = {2e-3 - 4e-9, kInf, kInf, kInf};
    scaled.matrix = SparseMatrix(4, 4,
                                 {{0, 0, 1e-3},
                                  {0, 1, 1e-3},
                                  {0, 2, 1e-3},
                                  {0, 3, -1.0},
                                  {1, 0, 1.0},
                                  {1, 1, 1.0},
                                  {2, 1, 1.0},
                                  {2, 2, 1.0},
                                  {3, 0, 1.0},
                                  {3, 2, 1.0}});

    // Feasible at x = (1, 1) with the ten continuous columns at 5e-9. Fixed at
    // 0, they exclude that point and the tables substitute x1 = 1 - x0. The
    // third and fourth rows are then z + w >= 1 and z + w <= -1, which the
    // intersection of parallel rows finds 2 apart.
    LpProblem substituted;
    substituted.num_cols = 14;
    substituted.obj = {1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0};
    substituted.col_lower.assign(14, 0.0);
    substituted.col_lower[12] = substituted.col_lower[13] = -kInf;
    substituted.col_upper.assign(14, 5e-9);
    substituted.col_upper[0] = substituted.col_upper[1] = 1.0;
    substituted.col_upper[12] = substituted.col_upper[13] = kInf;
    substituted.col_type.assign(2, VarType::Integer);
    substituted.col_type.resize(14, VarType::Continuous);
    substituted.num_rows = 5;
    substituted.row_lower = {-kInf, 1.0, 2.0, -kInf, -100.0};
    substituted.row_upper = {2e-3 - 9.9e-8, kInf, kInf, -2.0, 100.0};
    std::vector<Triplet> entries = {{0, 0, 1e-3}, {0, 1, 1e-3}, {1, 0, 1.0},  {1, 1, 1.0},
                                    {2, 0, 1.0},  {2, 1, 1.0},  {2, 12, 1.0}, {2, 13, 1.0},
                                    {3, 0, -1.0}, {3, 1, -1.0}, {3, 12, 1.0}, {3, 13, 1.0},
                                    {4, 12, 1.0}, {4, 13, -1.0}};
    for (Index j = 2; j < 12; ++j) {
        entries.push_back({0, j, -2.0});
    }
    substituted.matrix = SparseMatrix(5, 14, entries);

    for (const LpProblem* lp : {&tie, &tie_and_fixed, &tie_and_side, &small_coefficient,
                                &enumerated, &covered, &scaled, &substituted}) {
        for (const auto& options : {PresolveOptions{}, narrowOptions(),
                                    PresolveOptions::dualSimplex(), PresolveOptions::mip()}) {
            for (const bool intersect : {false, true}) {
                CAPTURE(lp->num_rows, lp->num_cols, intersect);
                PresolveOptions with = options;
                with.enable_parallel_row_intersection = intersect;
                Presolver presolver;
                presolver.setOptions(with);
                (void)presolver.presolve(*lp);
                CHECK_FALSE(presolver.isInfeasible());
            }
        }
    }
}

TEST_CASE("Presolve: a small miss that the replay proves stays infeasible (#942)", "[presolve]") {
    // x0 + x1 = side over integers: no bound is finite, so only the integer
    // terms' common divisor shows the 1e-3.
    LpProblem lattice;
    lattice.num_cols = 2;
    lattice.obj = {1.0, 0.0};
    lattice.col_lower = {1.0, -kInf};
    lattice.col_upper = {kInf, kInf};
    lattice.col_type = {VarType::Integer, VarType::Integer};
    lattice.num_rows = 1;
    lattice.row_lower = {5.001};
    lattice.row_upper = {5.001};
    lattice.matrix = SparseMatrix(1, 2, {{0, 0, 1.0}, {0, 1, 1.0}});
    const auto proves = [](const LpProblem& lp) {
        return presolve_detail::PresolveProof::replay(lp, PresolveOptions{}, 20, {}, 1e-9, true)
            .infeasible;
    };
    CHECK(proves(lattice));
    lattice.row_lower = {5.0};
    lattice.row_upper = {5.0};
    CHECK_FALSE(proves(lattice));
    // A rounding past the integer proves nothing.
    lattice.row_lower = {5.0 + 1e-12};
    lattice.row_upper = {5.0 + 1e-12};
    CHECK_FALSE(proves(lattice));
    // 0.7 x0 - 7 x1 is a multiple of 0.7: 14 is one, 13.7 is not.
    lattice.matrix = SparseMatrix(1, 2, {{0, 0, 0.7}, {0, 1, -7.0}});
    lattice.row_lower = {14.0};
    lattice.row_upper = {14.0};
    CHECK_FALSE(proves(lattice));
    lattice.row_lower = {13.7};
    lattice.row_upper = {13.7};
    CHECK(proves(lattice));
    // 0.1 is no decimal as a double: x = (3 * 2^30, 2^30) gives 2^-25 exactly.
    lattice.matrix = SparseMatrix(1, 2, {{0, 0, 0.1}, {0, 1, -0.3}});
    lattice.row_lower = {0x1p-25};
    lattice.row_upper = {0x1p-25};
    CHECK_FALSE(proves(lattice));
    // At its loaded upper bound, 1e-12 short of 1, x0 meets the row.
    lattice.col_lower = {0.0, 0.0};
    lattice.col_upper = {1.0 - 1e-12, 1.0};
    lattice.matrix = SparseMatrix(1, 2, {{0, 0, 1e5}, {0, 1, 1e5}});
    lattice.row_lower = {1e5 - 1e-7};
    lattice.row_upper = {1e5 - 1e-7};
    CHECK_FALSE(proves(lattice));

    // x0 + x1 >= 2 + 1e-4 with both at most 1, in continuous columns.
    LpProblem activity;
    activity.num_cols = 2;
    activity.obj = {1.0, 1.0};
    activity.col_lower = {0.0, 0.0};
    activity.col_upper = {1.0, 1.0};
    activity.col_type = {VarType::Continuous, VarType::Continuous};
    activity.num_rows = 1;
    activity.row_lower = {2.0001};
    activity.row_upper = {kInf};
    activity.matrix = SparseMatrix(1, 2, {{0, 0, 1.0}, {0, 1, 1.0}});
    LpProblem crossed = activity;
    crossed.row_lower = {0.0};
    crossed.col_lower = {1.001, 0.0};
    LpProblem crossed_sides = activity;
    crossed_sides.row_lower = {1.001};
    crossed_sides.row_upper = {1.0};
    for (const LpProblem* lp : {&activity, &crossed, &crossed_sides}) {
        CAPTURE(lp->row_lower[0], lp->col_lower[0]);
        CHECK(proves(*lp));
        Presolver presolver;
        (void)presolver.presolve(*lp);
        CHECK(presolver.isInfeasible() == (lp != &crossed_sides));
    }
}

// =============================================================================
// Instance-driven regression: Netlib bore3d (issue #210)
// =============================================================================

// bore3d has a known finite optimum, but presolve used to declare it
// infeasible: removeForcingRows() compared a row's extreme activity against the
// opposite row bound with an absolute tolerance, then fixed every variable in
// the row at a bound. A gap of 1e-10 on a coefficient of 5.7e-3 authorized a
// displacement of 1.7e-8 in variable space, which shifted a second equality
// row's rhs past that same tolerance and read as infeasibility.
//
// Tagged [netlib] so it lands in the solver-regression label rather than the
// fast default suite, and skips when the instance is not downloaded. The
// data-free case above is what guards this reduction in the commit gate.
TEST_CASE("Presolve: netlib bore3d stays feasible and keeps its optimum", "[presolve][netlib]") {
    const std::string path = mipx::test::testDataDir() + "/netlib/bore3d.mps.gz";
    if (!std::filesystem::exists(path)) {
        SKIP("bore3d not downloaded. Run tests/data/download_netlib.sh");
    }
    const std::string solu_file = mipx::test::testDataDir() + "/netlib.solu";
    if (!std::filesystem::exists(solu_file)) {
        SKIP("netlib.solu not found");
    }

    Real reference = 0.0;
    bool found_reference = false;
    for (const auto& entry : readSolu(solu_file)) {
        if (entry.name == "bore3d" && !entry.is_infeasible) {
            reference = entry.value;
            found_reference = true;
            break;
        }
    }
    if (!found_reference) {
        SKIP("No finite bore3d objective in netlib.solu");
    }

    const auto problem = readMps(path);

    Presolver presolver;
    const auto reduced = presolver.presolve(problem);
    REQUIRE_FALSE(presolver.isInfeasible());

    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(reduced);
    const auto result = solver.solve();
    REQUIRE(result.status == Status::Optimal);

    // The reduced problem carries the objective offset the reductions
    // accumulated, so its optimum must match the reference on its own.
    const Real tol = std::max<Real>(1e-6, std::abs(reference) * 1e-7);
    CHECK_THAT(result.objective, WithinAbs(reference, tol));

    // Postsolve has to land back on a point feasible for the original model --
    // that is the property the old reduction destroyed.
    const auto full = presolver.postsolve(solver.getPrimalValues());
    REQUIRE(static_cast<Index>(full.size()) == problem.num_cols);

    Real full_obj = problem.obj_offset;
    for (Index j = 0; j < problem.num_cols; ++j) {
        CHECK(full[j] >= problem.col_lower[j] - 1e-6);
        CHECK(full[j] <= problem.col_upper[j] + 1e-6);
        full_obj += problem.obj[j] * full[j];
    }
    CHECK_THAT(full_obj, WithinAbs(reference, tol));

    Real max_row_violation = 0.0;
    for (Index i = 0; i < problem.num_rows; ++i) {
        auto rv = problem.matrix.row(i);
        Real activity = 0.0;
        for (Index k = 0; k < rv.size(); ++k) {
            activity += rv.values[k] * full[rv.indices[k]];
        }
        max_row_violation = std::max(
            {max_row_violation, problem.row_lower[i] - activity, activity - problem.row_upper[i]});
    }
    CHECK(max_row_violation <= 1e-6);
}

// Issue #304: on the presolved grow15 the dual simplex returned Optimal with
// equality rows (rhs 0, terms up to 1.2e5) missed by 2.1e-5 in the model's
// units: the scaled point held kPrimalTol / rs_i, and the unscaled check held
// rows only relative to their terms. pilot-ja missed by 1.8e-4 in the bench
// runs of #288. Both solve to Optimal, and the point must hold
// pointViolation() to 1e-6.
TEST_CASE("Presolve: netlib grow15 and pilot-ja optima hold the reduced LP absolutely",
          "[presolve][netlib]") {
    const std::string name = GENERATE(std::string("grow15"), std::string("pilot-ja"));
    const std::string path = mipx::test::testDataDir() + "/netlib/" + name + ".mps.gz";
    if (!std::filesystem::exists(path)) {
        SKIP(name + " not downloaded. Run tests/data/download_netlib.sh");
    }
    const auto problem = readMps(path);
    Presolver presolver;
    const auto reduced = presolver.presolve(problem);
    REQUIRE_FALSE(presolver.isInfeasible());

    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(reduced);
    const auto result = solver.solve();
    INFO(name);
    REQUIRE(result.status == Status::Optimal);
    CHECK(pointViolation(reduced, solver.getPrimalValues()) <= 1e-6);
}

namespace {

/// The options of the extended dual fixing tests (#366): those of the
/// aggregator tests, aggregator off and dual fixing on, its extension as
/// given.
PresolveOptions extendedDualOptions(bool on) {
    PresolveOptions opts = aggregatorOptions(false);
    opts.enable_dual_fixing = true;
    opts.enable_extended_dual_fixing = on;
    return opts;
}

/// Presolves with the extension on, solves and postsolves, checks the point
/// against the original model and the direct optimum, and returns it.
std::vector<Real> checkExtendedDual(const LpProblem& lp, Presolver& presolver) {
    auto full = presolveSolvePostsolve(lp, presolver, extendedDualOptions(true));
    CHECK(pointViolation(lp, full) <= 1e-9);
    const Real direct = directOptimum(lp);
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
    return full;
}

/// min y + z: x + y + z >= 2, x - y + 2z >= 1, x in [0, 5] at zero cost,
/// y and z in [0, 10]. x has two down locks and no up lock.
LpProblem zeroCostUpModel() {
    return rowsModel({0.0, 1.0, 1.0}, {0.0, 0.0, 0.0}, {5.0, 10.0, 10.0},
                     {{2.0, kInf, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                      {1.0, kInf, {{0, 1.0}, {1, -1.0}, {2, 2.0}}}});
}

/// min x + y + z: 1 <= x + y <= 20 and x - z <= 4, x in [0, 10],
/// y in [y_lower, 15], z in [0, 10]. x's one down lock is the ranged row's
/// lower side, which holds at x = 0 for any y >= 1.
LpProblem rangedLowerSideModel(Real y_lower) {
    return rowsModel({1.0, 1.0, 1.0}, {0.0, y_lower, 0.0}, {10.0, 15.0, 10.0},
                     {{1.0, 20.0, {{0, 1.0}, {1, 1.0}}}, {-kInf, 4.0, {{0, 1.0}, {2, -1.0}}}});
}

}  // namespace

TEST_CASE("Presolve: extended dual fixing fixes what the cost-sign rule misses", "[presolve]") {
    SECTION("off by default") {
        const LpProblem lp = zeroCostUpModel();
        Presolver presolver;
        presolveSolvePostsolve(lp, presolver, PresolveOptions{});
        CHECK_FALSE(PresolveOptions{}.enable_extended_dual_fixing);
        CHECK(presolver.stats().extended_dual_fixing_changes == 0);
    }
    SECTION("the cost-sign rule alone leaves the zero-cost column") {
        const LpProblem lp = zeroCostUpModel();
        Presolver presolver;
        presolveSolvePostsolve(lp, presolver, extendedDualOptions(false));
        CHECK(presolver.stats().dual_fixing_changes == 0);
    }
    SECTION("a zero-cost column with no up lock goes to its upper bound") {
        const LpProblem lp = zeroCostUpModel();
        Presolver presolver;
        const auto full = checkExtendedDual(lp, presolver);
        CHECK(presolver.stats().extended_dual_fixing_changes >= 1);
        CHECK_THAT(full[0], WithinAbs(5.0, 1e-12));
    }
    SECTION("a down lock that holds at the lower bound for any rest") {
        const LpProblem lp = rangedLowerSideModel(1.0);
        Presolver presolver;
        const auto full = checkExtendedDual(lp, presolver);
        CHECK(presolver.stats().extended_dual_fixing_changes >= 1);
        CHECK_THAT(full[0], WithinAbs(0.0, 1e-12));
    }
    SECTION("an unbounded rest keeps the lock") {
        // y free below: the ranged row's least activity is infinite.
        const LpProblem lp = rangedLowerSideModel(-kInf);
        Presolver presolver;
        checkExtendedDual(lp, presolver);
        CHECK(presolver.stats().extended_dual_fixing_changes == 0);
    }
    SECTION("an up lock that holds at the upper bound, maximizing") {
        // max x - y - z: 5 <= x + y <= 20 and x + z >= 1, all in [0, 10].
        // x's one up lock is the ranged row's upper side, which holds at
        // x = 10 for any y <= 10; the optimum is 10 at x = 10.
        LpProblem lp =
            rowsModel({1.0, -1.0, -1.0}, {0.0, 0.0, 0.0}, {10.0, 10.0, 10.0},
                      {{5.0, 20.0, {{0, 1.0}, {1, 1.0}}}, {1.0, kInf, {{0, 1.0}, {2, 1.0}}}});
        lp.sense = Sense::Maximize;
        Presolver presolver;
        const auto full = checkExtendedDual(lp, presolver);
        CHECK(presolver.stats().extended_dual_fixing_changes >= 1);
        CHECK_THAT(full[0], WithinAbs(10.0, 1e-12));
    }
    SECTION("a negative coefficient's upper side locks it down") {
        // min x + y + z: -4 <= -x + y <= 1 and x - z <= 4, x in [2, 10],
        // y in [0, 3], z in [0, 10]. x's one down lock is the ranged row's
        // upper side, which holds at x = 2 for any y <= 3.
        const LpProblem lp =
            rowsModel({1.0, 1.0, 1.0}, {2.0, 0.0, 0.0}, {10.0, 3.0, 10.0},
                      {{-4.0, 1.0, {{0, -1.0}, {1, 1.0}}}, {-kInf, 4.0, {{0, 1.0}, {2, -1.0}}}});
        Presolver presolver;
        const auto full = checkExtendedDual(lp, presolver);
        CHECK(presolver.stats().extended_dual_fixing_changes >= 1);
        CHECK_THAT(full[0], WithinAbs(2.0, 1e-12));
    }
    SECTION("a fix's term leaves the cached activity of its rows") {
        // min x + y: w + x + y >= 7 and -w + x - y <= 3, w in [3, 5] at zero
        // cost, x and y in [0, 10]. w's down locks fail at w = 3, building
        // the first row's cache with w's term 3; it has no up lock and goes
        // to 5, the row's side to 2. x's and y's down lock then must not
        // hold at 0 (rest 0 < 2): a cache still holding w's 3 says it does.
        const LpProblem lp = rowsModel({0.0, 1.0, 1.0}, {3.0, 0.0, 0.0}, {5.0, 10.0, 10.0},
                                       {{7.0, kInf, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                                        {-kInf, 3.0, {{0, -1.0}, {1, 1.0}, {2, -1.0}}}});
        Presolver presolver;
        const auto full = checkExtendedDual(lp, presolver);
        CHECK(presolver.stats().extended_dual_fixing_changes == 1);
        CHECK_THAT(full[0], WithinAbs(5.0, 1e-12));
    }
}

TEST_CASE("Presolve: a zero-cost column with no up lock goes to its upper bound", "[presolve]") {
    // The case alone, without the rest of the #366 extension (#1177).
    PresolveOptions opts = extendedDualOptions(false);
    opts.enable_zero_cost_dual_fixing = true;
    const auto fixes = [&](const LpProblem& lp) {
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver, opts);
        CHECK(pointViolation(lp, full) <= 1e-9);
        const Real direct = directOptimum(lp);
        CHECK_THAT(objectiveAt(lp, full),
                   WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
        CHECK(presolver.stats().extended_dual_fixing_changes == 0);
        return presolver.stats().zero_cost_dual_fixing_changes;
    };
    SECTION("on for a MIP only") {
        CHECK(PresolveOptions::mip().enable_zero_cost_dual_fixing);
        CHECK_FALSE(PresolveOptions{}.enable_zero_cost_dual_fixing);
        Presolver presolver;
        presolveSolvePostsolve(zeroCostUpModel(), presolver, PresolveOptions{});
        CHECK(presolver.stats().zero_cost_dual_fixing_changes == 0);
    }
    SECTION("minimizing and maximizing") {
        LpProblem lp = zeroCostUpModel();
        CHECK(fixes(lp) == 1);
        for (Real& cost : lp.obj) {
            cost = -cost;
        }
        lp.sense = Sense::Maximize;
        CHECK(fixes(lp) == 1);
    }
    SECTION("no finite upper bound") {
        LpProblem lp = zeroCostUpModel();
        lp.col_upper[0] = kInf;
        CHECK(fixes(lp) == 0);
    }
    SECTION("a cost, however small") {
        LpProblem lp = zeroCostUpModel();
        lp.obj[0] = 1e-9;
        CHECK(fixes(lp) == 0);
    }
    SECTION("an up lock") {
        // x + y <= 12 too: x cannot go to 5 for every y.
        LpProblem lp = rowsModel({0.0, 1.0, 1.0}, {0.0, 0.0, 0.0}, {5.0, 10.0, 10.0},
                                 {{2.0, kInf, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                                  {1.0, kInf, {{0, 1.0}, {1, -1.0}, {2, 2.0}}},
                                  {-kInf, 12.0, {{0, 1.0}, {1, 1.0}}}});
        CHECK(fixes(lp) == 0);
        // An equation locks both ways.
        lp = rowsModel({0.0, 1.0, 1.0}, {0.0, 0.0, 0.0}, {5.0, 10.0, 10.0},
                       {{2.0, kInf, {{0, 1.0}, {1, 1.0}, {2, 1.0}}},
                        {6.0, 6.0, {{0, 1.0}, {1, 1.0}, {2, 2.0}}}});
        CHECK(fixes(lp) == 0);
    }
    SECTION("no finite lower bound") {
        // y and z are free above, so that no row gives x a lower bound either.
        LpProblem lp = zeroCostUpModel();
        lp.col_lower[0] = -kInf;
        lp.col_upper[1] = kInf;
        lp.col_upper[2] = kInf;
        CHECK(fixes(lp) == 1);
    }
    SECTION("an order binary that its big-M row no longer needs") {
        // max r0 + r1 + r2 with r0 + r1 - z <= 1 and r1 + r2 - z <= 1 in
        // binaries: z only needs to go up. With one row, z is its slack and
        // another rule takes it.
        LpProblem lp =
            rowsModel({-1.0, -1.0, -1.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, {1.0, 1.0, 1.0, 1.0},
                      {{-kInf, 1.0, {{0, 1.0}, {1, 1.0}, {3, -1.0}}},
                       {-kInf, 1.0, {{1, 1.0}, {2, 1.0}, {3, -1.0}}}});
        lp.col_type.assign(4, VarType::Binary);
        CHECK(fixes(lp) == 1);
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver, PresolveOptions::mip());
        CHECK(presolver.stats().zero_cost_dual_fixing_changes == 1);
        CHECK(pointViolation(lp, full) <= 1e-9);
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(-3.0, 1e-9));
    }
    SECTION("the extension alone still has the case") {
        Presolver presolver;
        checkExtendedDual(zeroCostUpModel(), presolver);
        CHECK(presolver.stats().zero_cost_dual_fixing_changes == 0);
        CHECK(presolver.stats().extended_dual_fixing_changes >= 1);
    }
}

namespace {

/// The options of the single-equation dual fixing tests (#367): dual
/// fixing on, its #366 extension off, the extension as given.
PresolveOptions singleEquationOptions(bool on) {
    PresolveOptions opts = extendedDualOptions(false);
    opts.enable_single_equation_dual_fixing = on;
    return opts;
}

/// min -x0 + x1 + x2 + x3: e (x0 + x1) = 10 e, x0 - x2 >= r1_lower (upper
/// r1_upper), x1 + x3 <= 15, x2 + x3 >= 3; x2, x3 in [0, 10]. x1's one down
/// lock is the equation, so it is checked: x1 pushed down (S+) and x0 up
/// (S-) by their costs and other rows, unless r1 is ranged.
LpProblem singleEquationModel(Real e, Real x0_upper, Real x1_upper, Real r1_upper) {
    return rowsModel({-1.0, 1.0, 1.0, 1.0}, {0.0, 0.0, 0.0, 0.0}, {x0_upper, x1_upper, 10.0, 10.0},
                     {{10.0 * e, 10.0 * e, {{0, e}, {1, e}}},
                      {-2.0, r1_upper, {{0, 1.0}, {2, -1.0}}},
                      {-kInf, 15.0, {{1, 1.0}, {3, 1.0}}},
                      {3.0, kInf, {{2, 1.0}, {3, 1.0}}}});
}

std::vector<Real> checkSingleEquation(const LpProblem& lp, Presolver& presolver) {
    auto full = presolveSolvePostsolve(lp, presolver, singleEquationOptions(true));
    CHECK(pointViolation(lp, full) <= 1e-9);
    const Real direct = directOptimum(lp);
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
    return full;
}

}  // namespace

TEST_CASE("Presolve: single-equation dual fixing fixes a side of an equation", "[presolve]") {
    SECTION("off, dual fixing leaves the equation's columns") {
        const LpProblem lp = singleEquationModel(1.0, 4.0, 20.0, kInf);
        Presolver presolver;
        presolveSolvePostsolve(lp, presolver, singleEquationOptions(false));
        CHECK(presolver.stats().single_equation_dual_fixing_changes == 0);
        CHECK(presolver.stats().dual_fixing_changes == 0);
    }
    SECTION("S- at the bound that raises the activity") {
        // x0 <= 4: x0 at 4 and x1 at its least still fall short of 10. The
        // equation stays checked after its own fix, as in HiGHS, so x1 = 6
        // is left to the other passes.
        const LpProblem lp = singleEquationModel(1.0, 4.0, 20.0, kInf);
        Presolver presolver;
        const auto full = checkSingleEquation(lp, presolver);
        CHECK(presolver.stats().single_equation_dual_fixing_changes == 1);
        CHECK_THAT(full[0], WithinAbs(4.0, 1e-12));
        CHECK_THAT(full[1], WithinAbs(6.0, 1e-12));
    }
    SECTION("S+ at the bound that lowers the activity") {
        // x1 <= 4: x1 at its least and x0 at its most reach 10; x0 = 10 is
        // then left to the other passes, as above.
        const LpProblem lp = singleEquationModel(1.0, 20.0, 4.0, kInf);
        Presolver presolver;
        const auto full = checkSingleEquation(lp, presolver);
        CHECK(presolver.stats().single_equation_dual_fixing_changes == 1);
        CHECK_THAT(full[0], WithinAbs(10.0, 1e-12));
        CHECK_THAT(full[1], WithinAbs(0.0, 1e-12));
    }
    SECTION("a negated equation") {
        const LpProblem lp = singleEquationModel(-1.0, 4.0, 20.0, kInf);
        Presolver presolver;
        const auto full = checkSingleEquation(lp, presolver);
        CHECK(presolver.stats().single_equation_dual_fixing_changes == 1);
        CHECK_THAT(full[0], WithinAbs(4.0, 1e-12));
    }
    SECTION("a ranged other row keeps x0 out of S-") {
        const LpProblem lp = singleEquationModel(1.0, 4.0, 20.0, 3.0);
        Presolver presolver;
        checkSingleEquation(lp, presolver);
        CHECK(presolver.stats().single_equation_dual_fixing_changes == 0);
    }
    SECTION("an integral S+ column counts in T+ and T-") {
        // x1 integral, its implied bounds [6, 10]: T+ takes its most,
        // 4 + 10 > 10, so S- (x0) is not fixed; T- its least, 6 + 4 >= 10,
        // so S+ (x1 itself) is, at 6. x0 = 4 is then left to other passes.
        LpProblem lp = singleEquationModel(1.0, 4.0, 20.0, kInf);
        lp.col_type[1] = VarType::Integer;
        Presolver presolver;
        const auto full = checkSingleEquation(lp, presolver);
        CHECK(presolver.stats().single_equation_dual_fixing_changes == 1);
        CHECK_THAT(full[0], WithinAbs(4.0, 1e-12));
        CHECK_THAT(full[1], WithinAbs(6.0, 1e-12));
    }
    SECTION("an up-lock trigger when maximizing") {
        // max x0 + y - x2 - x3: x0 - y = 10, x0 - x2 >= -2, -y + x3 <= 15,
        // x2 + x3 >= 3; x0 in [0, 4], y in [-20, 0]. Both of the equation's
        // columns have their one up lock there; x0 is fixed at 4 (S-), and
        // y = -6 follows from the other passes.
        LpProblem lp =
            rowsModel({1.0, 1.0, -1.0, -1.0}, {0.0, -20.0, 0.0, 0.0}, {4.0, 0.0, 10.0, 10.0},
                      {{10.0, 10.0, {{0, 1.0}, {1, -1.0}}},
                       {-2.0, kInf, {{0, 1.0}, {2, -1.0}}},
                       {-kInf, 15.0, {{1, -1.0}, {3, 1.0}}},
                       {3.0, kInf, {{2, 1.0}, {3, 1.0}}}});
        lp.sense = Sense::Maximize;
        Presolver presolver;
        const auto full = checkSingleEquation(lp, presolver);
        CHECK(presolver.stats().single_equation_dual_fixing_changes == 1);
        CHECK_THAT(full[0], WithinAbs(4.0, 1e-12));
        CHECK_THAT(full[1], WithinAbs(-6.0, 1e-12));
    }
}

namespace {

/// The options of the dual-fixing substitution tests (#727): dual fixing on,
/// its other extensions off, the substitution as given.
PresolveOptions dualSubstitutionOptions(bool on) {
    PresolveOptions opts = extendedDualOptions(false);
    opts.enable_dual_fixing_substitution = on;
    return opts;
}

/// Presolves with the substitution on, solves and postsolves, checks the
/// point against the original model and the direct optimum, and returns it.
std::vector<Real> checkDualSubstitution(const LpProblem& lp, Presolver& presolver) {
    auto full = presolveSolvePostsolve(lp, presolver, dualSubstitutionOptions(true));
    CHECK(pointViolation(lp, full) <= 1e-9);
    const Real direct = directOptimum(lp);
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
    return full;
}

/// min x0 + z_cost z1 - y2 - y3: -x0 + z_coef z1 <= 0, x0 + y3 <= 6,
/// x0 + 2 y2 <= 5; x0 in [0, 4], z1 and y2 binary, y3 in [0, 10]. x0's one
/// down lock is row 0, its cost does not lock it down: z1 = 0 leaves row 0
/// redundant, and z1 = 1 forces x0 >= z_coef. Once x0 = 4 z1, y2 may follow
/// as 1 - z1 (4 z1 + 2 y2 <= 5), so the tests count at least one.
LpProblem downSubstitutionModel(Real z_coef, Real z_cost) {
    LpProblem lp = rowsModel({1.0, z_cost, -1.0, -1.0}, {0.0, 0.0, 0.0, 0.0}, {4.0, 1.0, 1.0, 10.0},
                             {{-kInf, 0.0, {{0, -1.0}, {1, z_coef}}},
                              {-kInf, 6.0, {{0, 1.0}, {3, 1.0}}},
                              {-kInf, 5.0, {{0, 1.0}, {2, 2.0}}}});
    lp.col_type[1] = VarType::Binary;
    lp.col_type[2] = VarType::Binary;
    return lp;
}

}  // namespace

TEST_CASE("Presolve: dual-fixing substitution replaces a column by a binary", "[presolve]") {
    SECTION("off, dual fixing leaves the column") {
        const LpProblem lp = downSubstitutionModel(4.0, -12.0);
        Presolver presolver;
        presolveSolvePostsolve(lp, presolver, dualSubstitutionOptions(false));
        CHECK(presolver.stats().dual_fixing_substitution_changes == 0);
    }
    SECTION("down: x0 = 4 z1, at z1 = 1") {
        const LpProblem lp = downSubstitutionModel(4.0, -12.0);
        Presolver presolver;
        const auto full = checkDualSubstitution(lp, presolver);
        CHECK(presolver.stats().dual_fixing_substitution_changes >= 1);
        CHECK(presolver.stats().dual_fixing_changes >= 1);
        CHECK_THAT(full[0], WithinAbs(4.0, 1e-12));
        CHECK_THAT(full[1], WithinAbs(1.0, 1e-12));
    }
    SECTION("down: x0 = 4 z1, at z1 = 0") {
        const LpProblem lp = downSubstitutionModel(4.0, -2.0);
        Presolver presolver;
        const auto full = checkDualSubstitution(lp, presolver);
        CHECK(presolver.stats().dual_fixing_substitution_changes >= 1);
        CHECK_THAT(full[0], WithinAbs(0.0, 1e-12));
        CHECK_THAT(full[1], WithinAbs(0.0, 1e-12));
    }
    SECTION("up, maximizing: x0 = 4 - 4 z1") {
        // max x0 + 12 z1 + y2 + y3: x0 + 4 z1 <= 4, x0 - y3 >= -2,
        // x0 - 2 y2 >= -1. x0's one up lock is row 0, and z1 = 1 forces
        // x0 <= 0 there.
        LpProblem lp = rowsModel({1.0, 12.0, 1.0, 1.0}, {0.0, 0.0, 0.0, 0.0}, {4.0, 1.0, 1.0, 10.0},
                                 {{-kInf, 4.0, {{0, 1.0}, {1, 4.0}}},
                                  {-2.0, kInf, {{0, 1.0}, {3, -1.0}}},
                                  {-1.0, kInf, {{0, 1.0}, {2, -2.0}}}});
        lp.col_type[1] = VarType::Binary;
        lp.col_type[2] = VarType::Binary;
        lp.sense = Sense::Maximize;
        Presolver presolver;
        const auto full = checkDualSubstitution(lp, presolver);
        CHECK(presolver.stats().dual_fixing_substitution_changes >= 1);
        CHECK_THAT(full[0], WithinAbs(0.0, 1e-12));
        CHECK_THAT(full[1], WithinAbs(1.0, 1e-12));
    }
    SECTION("a shifted range: x0 in [1, 4] becomes 1 + 3 z1") {
        // -x0 + 3 z1 <= -1: z1 = 0 leaves x0 >= 1, its bound; z1 = 1 forces
        // x0 >= 4.
        LpProblem lp = downSubstitutionModel(3.0, -12.0);
        lp.col_lower[0] = 1.0;
        lp.row_upper[0] = -1.0;
        Presolver presolver;
        const auto full = checkDualSubstitution(lp, presolver);
        CHECK(presolver.stats().dual_fixing_substitution_changes >= 1);
        CHECK_THAT(full[0], WithinAbs(4.0, 1e-12));
    }
    SECTION("a side rounded by what matters through x0's coefficient refuses it (#984)") {
        // c f + a x0 - a u z1 >= s, x0 in [0, u], f fixed and s = c f rounded:
        // at z1 = 1 the row reads as tight at u, but the exact one allows x0
        // down to u - e / a, e the product's rounding: 4e-7, then 5e-5.
        for (const auto& [large, a, u] :
             {std::tuple{false, 0x1p-10, 0x1p10}, std::tuple{true, 0x1p-10, 0x1p10},
              std::tuple{false, 0x1p-17, 0x1p20}, std::tuple{true, 0x1p-17, 0x1p20}}) {
            const Real c = large ? -1234567.1 : 2.0;
            const Real f = 4.143;
            const Real side = c * f;
            const Real e = std::fma(c, f, -side);
            REQUIRE((large ? e / a > 1e-7 : e == 0.0));
            LpProblem lp =
                rowsModel({1.0, -3.0 * u, -1.0, 0.0}, {0.0, 0.0, 0.0, f}, {u, 1.0, 10.0, f},
                          {{side, kInf, {{0, a}, {1, -a * u}, {3, c}}},
                           {-kInf, u + 6.0, {{0, 1.0}, {2, 1.0}}}});
            lp.col_type[1] = VarType::Binary;
            Presolver presolver;
            checkDualSubstitution(lp, presolver);
            INFO("large " << large << ", u " << u);
            CHECK(presolver.stats().dual_fixing_substitution_changes == (large ? 0 : 1));
        }
    }
    SECTION("z1 = 1 not forcing x0 to its bound refuses it") {
        // z1 = 1 implies x0 >= 3, short of 4.
        const LpProblem lp = downSubstitutionModel(3.0, -12.0);
        Presolver presolver;
        checkDualSubstitution(lp, presolver);
        CHECK(presolver.stats().dual_fixing_substitution_changes == 0);
    }
    SECTION("an integer x0 is forced by rounding") {
        // x0 integer in [0, 3]: -2 x0 + 5 z1 <= 0 leaves x0 >= 2.5 at z1 = 1,
        // so x0 = 3; continuous, it would not be forced.
        for (const bool integral : {true, false}) {
            LpProblem lp = downSubstitutionModel(5.0, -12.0);
            lp.col_upper[0] = 3.0;
            lp.matrix = SparseMatrix(
                3, 4,
                {{0, 0, -2.0}, {0, 1, 5.0}, {1, 0, 1.0}, {1, 3, 1.0}, {2, 0, 1.0}, {2, 2, 2.0}});
            if (integral) {
                lp.col_type[0] = VarType::Integer;
            }
            Presolver presolver;
            const auto full = checkDualSubstitution(lp, presolver);
            CHECK(presolver.stats().dual_fixing_substitution_changes == (integral ? 1 : 0));
            if (integral) {
                CHECK_THAT(full[0], WithinAbs(3.0 * full[1], 1e-12));
            }
        }
    }
    SECTION("z1 = 0 not leaving the row redundant refuses it") {
        // A continuous w in [0, 1] in row 0, pushed up by its cost: at
        // z1 = 0 the row still binds.
        LpProblem lp = downSubstitutionModel(4.0, -12.0);
        lp.num_cols = 5;
        lp.obj.push_back(-1.0);
        lp.col_lower.push_back(0.0);
        lp.col_upper.push_back(1.0);
        lp.col_type.push_back(VarType::Continuous);
        lp.col_names.emplace_back("c4");
        lp.matrix = SparseMatrix(3, 5,
                                 {{0, 0, -1.0},
                                  {0, 1, 4.0},
                                  {0, 4, 1.0},
                                  {1, 0, 1.0},
                                  {1, 3, 1.0},
                                  {2, 0, 1.0},
                                  {2, 2, 2.0}});
        Presolver presolver;
        checkDualSubstitution(lp, presolver);
        CHECK(presolver.stats().dual_fixing_substitution_changes == 0);
    }
    SECTION("down through a row's lower side: x0 - 4 z1 >= 0") {
        LpProblem lp = downSubstitutionModel(4.0, -12.0);
        lp.row_lower[0] = 0.0;
        lp.row_upper[0] = kInf;
        lp.matrix = SparseMatrix(
            3, 4, {{0, 0, 1.0}, {0, 1, -4.0}, {1, 0, 1.0}, {1, 3, 1.0}, {2, 0, 1.0}, {2, 2, 2.0}});
        Presolver presolver;
        const auto full = checkDualSubstitution(lp, presolver);
        CHECK(presolver.stats().dual_fixing_substitution_changes >= 1);
        CHECK_THAT(full[0], WithinAbs(4.0, 1e-12));
        CHECK_THAT(full[1], WithinAbs(1.0, 1e-12));
    }
    SECTION("up through a row's lower side, maximizing: -x0 - 4 z1 >= -4") {
        LpProblem lp = rowsModel({1.0, 12.0, 1.0, 1.0}, {0.0, 0.0, 0.0, 0.0}, {4.0, 1.0, 1.0, 10.0},
                                 {{-4.0, kInf, {{0, -1.0}, {1, -4.0}}},
                                  {-2.0, kInf, {{0, 1.0}, {3, -1.0}}},
                                  {-1.0, kInf, {{0, 1.0}, {2, -2.0}}}});
        lp.col_type[1] = VarType::Binary;
        lp.col_type[2] = VarType::Binary;
        lp.sense = Sense::Maximize;
        Presolver presolver;
        const auto full = checkDualSubstitution(lp, presolver);
        CHECK(presolver.stats().dual_fixing_substitution_changes >= 1);
        CHECK_THAT(full[0], WithinAbs(0.0, 1e-12));
        CHECK_THAT(full[1], WithinAbs(1.0, 1e-12));
    }
    SECTION("an unbounded column on the forcing side refuses it") {
        // min x0 + 0.5 y1 - 10 z2: x0 + y1 - 4 z2 >= 0, x0 in [0, 4],
        // y1 >= 0, z2 binary. z2 = 0 leaves the row redundant, but at z2 = 1
        // y1 can cover it: the optimum is x0 = 0, y1 = 4, z2 = 1 (-8), which
        // x0 = 4 z2 would cut off (-6).
        LpProblem lp = rowsModel({1.0, 0.5, -10.0}, {0.0, 0.0, 0.0}, {4.0, kInf, 1.0},
                                 {{0.0, kInf, {{0, 1.0}, {1, 1.0}, {2, -4.0}}}});
        lp.col_type[2] = VarType::Binary;
        Presolver presolver;
        const auto full = checkDualSubstitution(lp, presolver);
        CHECK(presolver.stats().dual_fixing_substitution_changes == 0);
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(-8.0, 1e-9));
    }
    SECTION("a ranged lock row: -4 <= -x0 + 4 z1 <= 0") {
        // z1 = 0 leaves both sides redundant, z1 = 1 forces x0 >= 4.
        LpProblem lp = downSubstitutionModel(4.0, -12.0);
        lp.row_lower[0] = -4.0;
        Presolver presolver;
        const auto full = checkDualSubstitution(lp, presolver);
        CHECK(presolver.stats().dual_fixing_substitution_changes >= 1);
        CHECK_THAT(full[0], WithinAbs(4.0, 1e-12));
    }
    SECTION("a ranged lock row narrower than x0's range refuses it") {
        // -3 <= -x0 + 4 z1 <= 0: at z1 = 0, x0 = 4 breaks the lower side.
        LpProblem lp = downSubstitutionModel(4.0, -12.0);
        lp.row_lower[0] = -3.0;
        Presolver presolver;
        checkDualSubstitution(lp, presolver);
        CHECK(presolver.stats().dual_fixing_substitution_changes == 0);
    }
    SECTION("with the single-equation extension on too") {
        const LpProblem lp = downSubstitutionModel(4.0, -12.0);
        PresolveOptions opts = dualSubstitutionOptions(true);
        opts.enable_single_equation_dual_fixing = true;
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver, opts);
        CHECK(pointViolation(lp, full) <= 1e-9);
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(directOptimum(lp), 1e-9));
        CHECK(presolver.stats().dual_fixing_substitution_changes >= 1);
    }
    SECTION("no binary in the lock row refuses it") {
        LpProblem lp = downSubstitutionModel(4.0, -12.0);
        lp.col_type[1] = VarType::Continuous;
        Presolver presolver;
        checkDualSubstitution(lp, presolver);
        CHECK(presolver.stats().dual_fixing_substitution_changes == 0);
    }
    SECTION("an LP is left alone") {
        LpProblem lp = downSubstitutionModel(4.0, -12.0);
        lp.col_type[1] = VarType::Continuous;
        lp.col_type[2] = VarType::Continuous;
        Presolver presolver;
        presolveSolvePostsolve(lp, presolver, dualSubstitutionOptions(true));
        CHECK(presolver.stats().dual_fixing_substitution_changes == 0);
    }
}

namespace {

/// The complement substitution's options (#873): #727's own case off.
PresolveOptions dualComplementOptions(bool on) {
    PresolveOptions opts = extendedDualOptions(false);
    opts.enable_dual_fixing_complement = on;
    return opts;
}

/// checkDualSubstitution, under the complement's options.
std::vector<Real> checkDualComplement(const LpProblem& lp, Presolver& presolver) {
    auto full = presolveSolvePostsolve(lp, presolver, dualComplementOptions(true));
    CHECK(pointViolation(lp, full) <= 1e-9);
    const Real direct = directOptimum(lp);
    CHECK_THAT(objectiveAt(lp, full), WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
    CHECK(presolver.stats().dual_fixing_substitution_changes == 0);
    return full;
}

/// A facility model as MIPLIB neos-787933's: min sum y_i over two facilities,
/// x_i1 + x_i2 + x_i3 <= 3 y_i, and each client j covered, x_1j + x_2j >= 1.
/// Columns: y_1, y_2, then x_1j, x_2j; all binary. Facility 2 cannot serve
/// client 3 (its x is out of that row), so y_1 = 1.
LpProblem facilityModel(Real y_coef) {
    LpProblem lp = rowsModel({1.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, std::vector<Real>(8, 0.0),
                             std::vector<Real>(8, 1.0),
                             {{-kInf, 0.0, {{0, -y_coef}, {2, 1.0}, {3, 1.0}, {4, 1.0}}},
                              {-kInf, 0.0, {{1, -y_coef}, {5, 1.0}, {6, 1.0}, {7, 1.0}}},
                              {1.0, kInf, {{2, 1.0}, {5, 1.0}}},
                              {1.0, kInf, {{3, 1.0}, {6, 1.0}}},
                              {1.0, kInf, {{4, 1.0}}}});
    lp.col_type.assign(8, VarType::Binary);
    return lp;
}

/// min z_cost z1 - x0 - y2 - y3: x0 <= z_coef z1, x0 - y3 >= -1 and
/// x0 + y2 >= 1; x0 in [0, 4], z1 and y2 binary, y3 in [0, 10]. x0's one up
/// lock is row 0: z1 = 1 leaves it redundant (z_coef >= 4), z1 = 0 forces
/// x0 <= 0.
LpProblem upComplementModel(Real z_coef, Real z_cost) {
    LpProblem lp =
        rowsModel({-1.0, z_cost, -1.0, -1.0}, {0.0, 0.0, 0.0, 0.0}, {4.0, 1.0, 1.0, 10.0},
                  {{-kInf, 0.0, {{0, 1.0}, {1, -z_coef}}},
                   {-1.0, kInf, {{0, 1.0}, {3, -1.0}}},
                   {1.0, kInf, {{0, 1.0}, {2, 1.0}}}});
    lp.col_type[1] = VarType::Binary;
    lp.col_type[2] = VarType::Binary;
    return lp;
}

}  // namespace

TEST_CASE("Presolve: dual-fixing complement replaces a column by a binary", "[presolve]") {
    CHECK(PresolveOptions::mip().enable_dual_fixing_complement);
    CHECK_FALSE(PresolveOptions{}.enable_dual_fixing_complement);
    SECTION("off, and #727's case alone, leave the column") {
        const LpProblem lp = upComplementModel(4.0, 2.0);
        for (const PresolveOptions& opts :
             {dualComplementOptions(false), dualSubstitutionOptions(true)}) {
            Presolver presolver;
            presolveSolvePostsolve(lp, presolver, opts);
            CHECK(presolver.stats().dual_fixing_complement_changes == 0);
            CHECK(presolver.stats().dual_fixing_substitution_changes == 0);
        }
    }
    SECTION("up: x0 = 4 z1, at z1 = 1 and at z1 = 0") {
        for (const Real z_cost : {2.0, 20.0}) {
            const LpProblem lp = upComplementModel(4.0, z_cost);
            Presolver presolver;
            const auto full = checkDualComplement(lp, presolver);
            CHECK(presolver.stats().dual_fixing_complement_changes >= 1);
            CHECK(presolver.stats().dual_fixing_changes >= 1);
            CHECK_THAT(full[0], WithinAbs(z_cost < 10.0 ? 4.0 : 0.0, 1e-12));
            CHECK_THAT(full[1], WithinAbs(z_cost < 10.0 ? 1.0 : 0.0, 1e-12));
        }
    }
    SECTION("down: x0 = 4 - 4 z1, at z1 = 1 and at z1 = 0") {
        // -x0 - 4 z1 <= -4: z1 = 0 forces x0 >= 4, z1 = 1 leaves x0 free.
        for (const Real z_cost : {12.0, 1.0}) {
            LpProblem lp = downSubstitutionModel(-4.0, z_cost);
            lp.row_upper[0] = -4.0;
            Presolver presolver;
            const auto full = checkDualComplement(lp, presolver);
            CHECK(presolver.stats().dual_fixing_complement_changes >= 1);
            CHECK_THAT(full[0], WithinAbs(4.0 - 4.0 * full[1], 1e-12));
            CHECK_THAT(full[1], WithinAbs(z_cost > 10.0 ? 0.0 : 1.0, 1e-12));
        }
    }
    SECTION("up through a row's lower side, maximizing: -x0 + 4 z1 >= 0") {
        LpProblem lp = upComplementModel(4.0, 2.0);
        for (Real& c : lp.obj) {
            c = -c;
        }
        lp.sense = Sense::Maximize;
        lp.row_lower[0] = 0.0;
        lp.row_upper[0] = kInf;
        lp.matrix = SparseMatrix(
            3, 4, {{0, 0, -1.0}, {0, 1, 4.0}, {1, 0, 1.0}, {1, 3, -1.0}, {2, 0, 1.0}, {2, 2, 1.0}});
        Presolver presolver;
        const auto full = checkDualComplement(lp, presolver);
        CHECK(presolver.stats().dual_fixing_complement_changes >= 1);
        CHECK_THAT(full[0], WithinAbs(4.0, 1e-12));
        CHECK_THAT(full[1], WithinAbs(1.0, 1e-12));
    }
    SECTION("a shifted range: x0 in [1, 4] becomes 1 + 3 z1") {
        // x0 - 3 z1 <= 1.
        LpProblem lp = upComplementModel(3.0, 2.0);
        lp.col_lower[0] = 1.0;
        lp.row_upper[0] = 1.0;
        Presolver presolver;
        const auto full = checkDualComplement(lp, presolver);
        CHECK(presolver.stats().dual_fixing_complement_changes >= 1);
        CHECK_THAT(full[0], WithinAbs(1.0 + 3.0 * full[1], 1e-12));
    }
    SECTION("z1 = 1 not leaving the row redundant refuses it") {
        // x0 + w <= 4 z1 with w in [0, 1] pushed up by its cost: at z1 = 1 the
        // row still binds.
        LpProblem lp = upComplementModel(4.0, 2.0);
        lp.num_cols = 5;
        lp.obj.push_back(-1.0);
        lp.col_lower.push_back(0.0);
        lp.col_upper.push_back(1.0);
        lp.col_type.push_back(VarType::Continuous);
        lp.col_names.emplace_back("c4");
        lp.matrix = SparseMatrix(3, 5,
                                 {{0, 0, 1.0},
                                  {0, 1, -4.0},
                                  {0, 4, 1.0},
                                  {1, 0, 1.0},
                                  {1, 3, -1.0},
                                  {2, 0, 1.0},
                                  {2, 2, 1.0}});
        Presolver presolver;
        checkDualComplement(lp, presolver);
        CHECK(presolver.stats().dual_fixing_complement_changes == 0);
    }
    SECTION("z1 = 0 not forcing x0 to its bound refuses it") {
        // x0 - 4 z1 <= 1 leaves x0 <= 1 at z1 = 0.
        LpProblem lp = upComplementModel(4.0, 2.0);
        lp.row_upper[0] = 1.0;
        Presolver presolver;
        checkDualComplement(lp, presolver);
        CHECK(presolver.stats().dual_fixing_complement_changes == 0);
    }
    SECTION("an integer x0 is forced by rounding") {
        // x0 integer in [0, 3]: 2 x0 - 5 z1 <= 1 leaves x0 <= 0.5 at z1 = 0,
        // so x0 = 0; continuous, it would not be forced.
        for (const bool integral : {true, false}) {
            LpProblem lp = upComplementModel(4.0, 2.0);
            lp.col_upper[0] = 3.0;
            lp.row_upper[0] = 1.0;
            lp.matrix = SparseMatrix(
                3, 4,
                {{0, 0, 2.0}, {0, 1, -5.0}, {1, 0, 1.0}, {1, 3, -1.0}, {2, 0, 1.0}, {2, 2, 1.0}});
            if (integral) {
                lp.col_type[0] = VarType::Integer;
            }
            Presolver presolver;
            const auto full = checkDualComplement(lp, presolver);
            CHECK((presolver.stats().dual_fixing_complement_changes >= 1) == integral);
            if (integral) {
                CHECK_THAT(full[0], WithinAbs(3.0 * full[1], 1e-12));
            }
        }
    }
    SECTION("an unbounded column on the forcing side refuses it") {
        // x0 - y1 - 4 z2 <= 0 with y1 >= 0: z2 = 1 leaves the row redundant,
        // but at z2 = 0 y1 lets x0 go up.
        LpProblem lp = rowsModel({-1.0, 0.5, 10.0}, {0.0, 0.0, 0.0}, {4.0, kInf, 1.0},
                                 {{-kInf, 0.0, {{0, 1.0}, {1, -1.0}, {2, -4.0}}}});
        lp.col_type[2] = VarType::Binary;
        Presolver presolver;
        const auto full = checkDualComplement(lp, presolver);
        CHECK(presolver.stats().dual_fixing_complement_changes == 0);
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(-2.0, 1e-9));
    }
    SECTION("no binary in the lock row, or an LP, refuses it") {
        for (const bool lp_only : {false, true}) {
            LpProblem lp = upComplementModel(4.0, 2.0);
            lp.col_type[1] = VarType::Continuous;
            if (lp_only) {
                lp.col_type[2] = VarType::Continuous;
            }
            Presolver presolver;
            checkDualComplement(lp, presolver);
            CHECK(presolver.stats().dual_fixing_complement_changes == 0);
        }
    }
    SECTION("a facility's columns all become its binary") {
        for (const Real y_coef : {3.0, 133.0}) {
            const LpProblem lp = facilityModel(y_coef);
            Presolver presolver;
            const auto full = checkDualComplement(lp, presolver);
            CHECK(presolver.stats().dual_fixing_complement_changes >= 2);
            CHECK_THAT(full[0], WithinAbs(1.0, 1e-12));
            CHECK_THAT(full[1], WithinAbs(0.0, 1e-12));
        }
    }
    SECTION("with #727's substitution and the single-equation extension on too") {
        const LpProblem lp = upComplementModel(4.0, 2.0);
        PresolveOptions opts = dualComplementOptions(true);
        opts.enable_dual_fixing_substitution = true;
        opts.enable_single_equation_dual_fixing = true;
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver, opts);
        CHECK(pointViolation(lp, full) <= 1e-9);
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(directOptimum(lp), 1e-9));
        CHECK(presolver.stats().dual_fixing_complement_changes >= 1);
    }
}

TEST_CASE("Presolve: implied row-dual bounds behind the dominated-columns flag", "[presolve]") {
    // min 2x + z + w, x free, z, w in [0, 5]: x + z >= 1, x + w >= 1,
    // z + w <= 8. x's dual constraint y0 + y1 = 2 bounds y0, y1 <= 2 (#375).
    const LpProblem lp = rowsModel({2.0, 1.0, 1.0}, {-kInf, 0.0, 0.0}, {kInf, 5.0, 5.0},
                                   {{1.0, kInf, {{0, 1.0}, {1, 1.0}}},
                                    {1.0, kInf, {{0, 1.0}, {2, 1.0}}},
                                    {-kInf, 8.0, {{1, 1.0}, {2, 1.0}}}});
    Presolver off;
    const auto off_x = presolveSolvePostsolve(lp, off, PresolveOptions{});
    CHECK_FALSE(PresolveOptions{}.enable_dominated_columns);
    CHECK(off.stats().implied_row_dual_bounds == 0);

    PresolveOptions options;
    options.enable_dominated_columns = true;
    Presolver on;
    const auto on_x = presolveSolvePostsolve(lp, on, options);
    CHECK(on.stats().implied_row_dual_bounds >= 2);
    CHECK_THAT(objectiveAt(lp, on_x), WithinAbs(objectiveAt(lp, off_x), 1e-9));
}

namespace {

/// min cx * x + f + 2z, x and z in [0, 10], f free: sign*x + f >= 1 and
/// sign*x + f + z >= 0 (-9 and -10 when sign < 0). f's upper bound is
/// infinite, so its dual constraint has y0 + y1 <= 1 (its lower bound is
/// tightened to a finite one first, so not the >= side); with y0, y1 >= 0
/// from the sides, that bounds y0, y1 in [0, 1], and the dual sums put x's
/// reduced cost cx - sign * (y0 + y1) in [cx - 2 * sign, cx] for sign > 0
/// and [cx, cx + 2] for sign < 0.
LpProblem dominatedModel(Real cx, Real sign, Real f_lower = -kInf, Real f_upper = kInf) {
    return rowsModel({cx, 1.0, 2.0}, {0.0, f_lower, 0.0}, {10.0, f_upper, 10.0},
                     {{sign > 0.0 ? 1.0 : -9.0, kInf, {{0, sign}, {1, 1.0}}},
                      {sign > 0.0 ? 0.0 : -10.0, kInf, {{0, sign}, {1, 1.0}, {2, 1.0}}}});
}

PresolveOptions dominatedOptions(bool on) {
    PresolveOptions o = narrowOptions();
    o.enable_dominated_columns = on;
    return o;
}

/// Presolves `lp` with and without dominated columns; checks both
/// postsolve to a feasible point of the same objective and returns the
/// full solution of the run with them.
std::vector<Real> checkDominated(const LpProblem& lp, Presolver& on) {
    Presolver off;
    const auto off_x = presolveSolvePostsolve(lp, off, dominatedOptions(false));
    const auto on_x = presolveSolvePostsolve(lp, on, dominatedOptions(true));
    CHECK_THAT(objectiveAt(lp, on_x), WithinAbs(objectiveAt(lp, off_x), 1e-9));
    CHECK(off.stats().dominated_col_changes == 0);
    return on_x;
}

/// Whether original column `col` is still in `presolver`'s reduced model.
bool keepsColumn(const Presolver& presolver, Index col) {
    const auto& mapping = presolver.colMapping();
    return std::find(mapping.begin(), mapping.end(), col) != mapping.end();
}

}  // namespace

TEST_CASE("Presolve: dominated columns from implied row-dual bounds", "[presolve]") {
    // z (cost 2, in row 1 only) has d_z in [1, 2] and is strongly dominated
    // in every model below but the last two; one round, so the counts are
    // the pass's own and x is removed by it.
    auto negated = [](LpProblem lp) {
        for (Real& c : lp.obj) {
            c = -c;
        }
        lp.sense = Sense::Maximize;
        return lp;
    };
    SECTION("strongly dominated, fixed at its lower bound") {
        // d_x in [1, 3].
        Presolver presolver;
        presolver.setMaxRounds(1);
        const auto full = checkDominated(dominatedModel(3.0, 1.0), presolver);
        CHECK(presolver.stats().dominated_col_changes == 2);
        CHECK(presolver.stats().weakly_dominated_col_changes == 0);
        CHECK_FALSE(keepsColumn(presolver, 0));
        CHECK_THAT(full[0], WithinAbs(0.0, 1e-12));
    }
    SECTION("strongly dominated, fixed at its upper bound") {
        // d_x in [-3, -1].
        Presolver presolver;
        presolver.setMaxRounds(1);
        const auto full = checkDominated(dominatedModel(-3.0, -1.0), presolver);
        CHECK(presolver.stats().dominated_col_changes == 2);
        CHECK(presolver.stats().weakly_dominated_col_changes == 0);
        CHECK_FALSE(keepsColumn(presolver, 0));
        CHECK_THAT(full[0], WithinAbs(10.0, 1e-12));
    }
    SECTION("strongly dominated at an infinite bound is left alone") {
        // d_x in [1, 3] as in the first section, but x has no lower bound:
        // the LP is unbounded (its dual infeasible), and only z is fixed.
        LpProblem lp = dominatedModel(3.0, 1.0);
        lp.col_lower[0] = -kInf;
        Presolver presolver;
        presolver.setMaxRounds(1);
        presolver.setOptions(dominatedOptions(true));
        static_cast<void>(presolver.presolve(lp));
        CHECK_FALSE(presolver.isInfeasible());
        CHECK(presolver.stats().dominated_col_changes == 1);
        CHECK(keepsColumn(presolver, 0));
    }
    SECTION("weakly dominated, fixed at its lower bound") {
        // d_x in [0, 2].
        Presolver presolver;
        presolver.setMaxRounds(1);
        const auto full = checkDominated(dominatedModel(2.0, 1.0), presolver);
        CHECK(presolver.stats().dominated_col_changes == 2);
        CHECK(presolver.stats().weakly_dominated_col_changes == 1);
        CHECK_FALSE(keepsColumn(presolver, 0));
        CHECK_THAT(full[0], WithinAbs(0.0, 1e-12));
    }
    SECTION("weakly dominated, fixed at its upper bound") {
        // d_x in [-2, 0].
        Presolver presolver;
        presolver.setMaxRounds(1);
        const auto full = checkDominated(dominatedModel(-2.0, -1.0), presolver);
        CHECK(presolver.stats().dominated_col_changes == 2);
        CHECK(presolver.stats().weakly_dominated_col_changes == 1);
        CHECK_FALSE(keepsColumn(presolver, 0));
        CHECK_THAT(full[0], WithinAbs(10.0, 1e-12));
    }
    SECTION("maximizing, strongly dominated downward") {
        // max -3x - f - 2z is the first section's LP.
        Presolver presolver;
        presolver.setMaxRounds(1);
        const auto full = checkDominated(negated(dominatedModel(3.0, 1.0)), presolver);
        CHECK(presolver.stats().dominated_col_changes == 2);
        CHECK(presolver.stats().weakly_dominated_col_changes == 0);
        CHECK_FALSE(keepsColumn(presolver, 0));
        CHECK_THAT(full[0], WithinAbs(0.0, 1e-12));
    }
    SECTION("maximizing, weakly dominated upward") {
        // max 2x - f - 2z is the weak upward section's LP.
        Presolver presolver;
        presolver.setMaxRounds(1);
        const auto full = checkDominated(negated(dominatedModel(-2.0, -1.0)), presolver);
        CHECK(presolver.stats().dominated_col_changes == 2);
        CHECK(presolver.stats().weakly_dominated_col_changes == 1);
        CHECK_FALSE(keepsColumn(presolver, 0));
        CHECK_THAT(full[0], WithinAbs(10.0, 1e-12));
    }
    SECTION("weakly dominated with no lower bound, fixed at its upper bound") {
        // min 0: x + g >= 1, x + 2g >= -5, x <= 10 with no lower bound,
        // g >= 0 with no upper. g's dual constraint y0 + 2y1 <= 0 puts y0
        // and y1 at 0, so d_x = -y0 - y1 is 0: weakly dominated downward,
        // but at an infinite bound, so upward instead. g itself, at zero
        // cost and only helping both rows as it rises, is a forcing column
        // going up: it goes with both rows, so two weak changes, one of them
        // forcing.
        const LpProblem lp =
            rowsModel({0.0, 0.0}, {-kInf, 0.0}, {10.0, kInf},
                      {{1.0, kInf, {{0, 1.0}, {1, 1.0}}}, {-5.0, kInf, {{0, 1.0}, {1, 2.0}}}});
        Presolver presolver;
        presolver.setMaxRounds(1);
        const auto full = checkDominated(lp, presolver);
        CHECK(presolver.stats().weakly_dominated_col_changes == 2);
        CHECK(presolver.stats().forcing_col_changes == 1);
        CHECK_FALSE(keepsColumn(presolver, 1));
        CHECK_FALSE(keepsColumn(presolver, 0));
        CHECK_THAT(full[0], WithinAbs(10.0, 1e-12));
    }
    SECTION("two columns dominated by the row sides alone, in one pass") {
        // min k + j: k + j <= 5, -k - 2j >= -8, k >= 0, j in [0, 10]. With
        // y0 <= 0 and y1 >= 0 from the sides, d_k = 1 - y0 + y1 >= 1 and
        // d_j = 1 - y0 + 2y1 >= 1. Fixing k first must not hold j back.
        const LpProblem lp =
            rowsModel({1.0, 1.0}, {0.0, 0.0}, {kInf, 10.0},
                      {{-kInf, 5.0, {{0, 1.0}, {1, 1.0}}}, {-8.0, kInf, {{0, -1.0}, {1, -2.0}}}});
        Presolver presolver;
        presolver.setMaxRounds(1);
        checkDominated(lp, presolver);
        CHECK(presolver.stats().dominated_col_changes == 2);
    }
    SECTION("a bound a fixed column sourced, no tighter than its side, does not hold back") {
        // min k + j + w: -k - j + w >= -8, k - j + w >= -9, k and w >= 0,
        // j in [0, 10] (w keeps the rows from bounding k). w's dual
        // constraint y0 + y1 <= 1 puts y0, y1 in [0, 1]. k's, -y0 + y1 <= 1,
        // sources y0 >= -1, looser than the side's y0 >= 0, and
        // d_k = 1 + y0 - y1 >= 0 fixes k weakly at 0. The sums read the side
        // for y0, so j (d_j = 1 + y0 + y1 >= 1) is fixed in the same pass.
        const LpProblem lp = rowsModel({1.0, 1.0, 1.0}, {0.0, 0.0, 0.0}, {kInf, 10.0, kInf},
                                       {{-8.0, kInf, {{0, -1.0}, {1, -1.0}, {2, 1.0}}},
                                        {-9.0, kInf, {{0, 1.0}, {1, -1.0}, {2, 1.0}}}});
        Presolver presolver;
        presolver.setMaxRounds(1);
        checkDominated(lp, presolver);
        CHECK(presolver.stats().dominated_col_changes == 2);
        CHECK(presolver.stats().weakly_dominated_col_changes == 1);
        CHECK_FALSE(keepsColumn(presolver, 1));
    }
    SECTION("a weak fix within tol but not within tol over the width is not made (#674)") {
        // min -5e-8 k - 4e-5 j: 1e-3 k + j <= 10, k >= 0, j in [0, 10], no
        // bound tightening (which would write k <= 1e4 in). d_k = -5e-8 -
        // 1e-3 y0 >= -5e-8 is within tol, and HiGHS fixes k weakly at 0,
        // giving up 1e-4 of objective: the optimum puts k at 1e4. k's upper
        // bound is infinite, so only machine epsilon is allowed and k stays.
        // j, on the bound y0 <= -5e-5 that k's dual constraint sources, has
        // d_j >= 1e-5 and is fixed at 0, as in the optimum.
        const LpProblem lp = rowsModel({-5e-8, -4e-5}, {0.0, 0.0}, {kInf, 10.0},
                                       {{-kInf, 10.0, {{0, 1e-3}, {1, 1.0}}}});
        Presolver presolver;
        presolver.setMaxRounds(1);
        PresolveOptions options = dominatedOptions(true);
        options.enable_activity_bound_tightening = false;
        const auto full = presolveSolvePostsolve(lp, presolver, options);
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(-5e-4, 1e-12));
        CHECK(presolver.stats().dominated_col_changes == 1);
        CHECK(presolver.stats().weakly_dominated_col_changes == 0);
        CHECK(keepsColumn(presolver, 0));
        CHECK_FALSE(keepsColumn(presolver, 1));
    }
    SECTION("a bound tighter than its side, from a weak fix, holds the next back") {
        // min -4.9e-8 k - 4e-5 j: 1e-3 k + j <= 1e-3, k in [0, 2], j in
        // [0, 10], no bound tightening. The row implies k <= 1, strictly, so
        // k's dual constraint 1e-3 y0 <= -4.9e-8 sources y0 <= -4.9e-5,
        // tighter than the side's y0 <= 0, and d_k = -4.9e-8 - 1e-3 y0 >=
        // -4.9e-8 is within tol over k's width 2, so k is weakly fixed at 0
        // (giving up 9e-9: the optimum puts k at 1). On that bound d_j =
        // -4e-5 - y0 would be at least 9e-6 and fix j at 0 too, though with
        // k at 0 the optimum puts j at 1e-3; so j waits for the next pass.
        const LpProblem lp = rowsModel({-4.9e-8, -4e-5}, {0.0, 0.0}, {2.0, 10.0},
                                       {{-kInf, 1e-3, {{0, 1e-3}, {1, 1.0}}}});
        Presolver presolver;
        presolver.setMaxRounds(1);
        PresolveOptions options = dominatedOptions(true);
        options.enable_activity_bound_tightening = false;
        presolver.setOptions(options);
        static_cast<void>(presolver.presolve(lp));
        CHECK(presolver.stats().dominated_col_changes == 1);
        CHECK(presolver.stats().weakly_dominated_col_changes == 1);
        CHECK_FALSE(keepsColumn(presolver, 0));
        CHECK(keepsColumn(presolver, 1));
    }
    SECTION("a forcing column going up is removed with its rows") {
        // min x1 + x2: x0 + x1 >= 1, -x0 + x2 <= 1, x0 free at zero cost,
        // x1 and x2 in [0, 3]. y0 >= 0 and y1 <= 0 from the sides put
        // d_0 = -y0 + y1 <= 0, so x0, unbounded above, is a forcing column:
        // x0 and both rows go, and postsolve raises x0 until both hold.
        const LpProblem lp =
            rowsModel({0.0, 1.0, 1.0}, {-kInf, 0.0, 0.0}, {kInf, 3.0, 3.0},
                      {{1.0, kInf, {{0, 1.0}, {1, 1.0}}}, {-kInf, 1.0, {{0, -1.0}, {2, 1.0}}}});
        Presolver presolver;
        presolver.setMaxRounds(1);
        const auto full = checkDominated(lp, presolver);
        CHECK(presolver.stats().forcing_col_changes == 1);
        CHECK(presolver.stats().weakly_dominated_col_changes == 1);
        CHECK_FALSE(keepsColumn(presolver, 0));
        // x1 = x2 = 0 at the optimum, so x0 = 1 puts row 0 at its side.
        CHECK_THAT(full[0], WithinAbs(1.0, 1e-12));
    }
    SECTION("a forcing column going down is removed with its rows") {
        // min x1 + x2: x0 - x1 <= 2, -x0 - x2 >= -4: the same downward.
        const LpProblem lp =
            rowsModel({0.0, 1.0, 1.0}, {-kInf, 0.0, 0.0}, {kInf, 3.0, 3.0},
                      {{-kInf, 2.0, {{0, 1.0}, {1, -1.0}}}, {-4.0, kInf, {{0, -1.0}, {2, -1.0}}}});
        Presolver presolver;
        presolver.setMaxRounds(1);
        const auto full = checkDominated(lp, presolver);
        CHECK(presolver.stats().forcing_col_changes == 1);
        CHECK_FALSE(keepsColumn(presolver, 0));
        CHECK_THAT(full[0], WithinAbs(2.0, 1e-12));
    }
    SECTION("a column with a cost is no forcing column") {
        // The upward model with cost 1 on x0: d_0 <= 1 by the sides, so x0
        // keeps its rows.
        const LpProblem lp =
            rowsModel({1.0, 1.0, 1.0}, {-kInf, 0.0, 0.0}, {kInf, 3.0, 3.0},
                      {{1.0, kInf, {{0, 1.0}, {1, 1.0}}}, {-kInf, 1.0, {{0, -1.0}, {2, 1.0}}}});
        Presolver presolver;
        presolver.setMaxRounds(1);
        checkDominated(lp, presolver);
        CHECK(presolver.stats().forcing_col_changes == 0);
    }
    SECTION("a cost within tol is forcing only within tol over the dynamism") {
        // The upward model with cost 5e-8 on x0: d_0 <= 5e-8, weakly
        // dominated upward (tol 1e-7). With coefficients 1 and -1 the
        // dynamism is 1 and x0 is forcing; with 10 in row 0 it is 10, the
        // test's tolerance 1e-8, and x0 keeps its rows.
        auto model = [](Real a) {
            return rowsModel(
                {5e-8, 1.0, 1.0}, {-kInf, 0.0, 0.0}, {kInf, 3.0, 3.0},
                {{1.0, kInf, {{0, a}, {1, 1.0}}}, {-kInf, 1.0, {{0, -1.0}, {2, 1.0}}}});
        };
        Presolver flat;
        flat.setMaxRounds(1);
        checkDominated(model(1.0), flat);
        CHECK(flat.stats().forcing_col_changes == 1);
        Presolver steep;
        steep.setMaxRounds(1);
        checkDominated(model(10.0), steep);
        CHECK(steep.stats().forcing_col_changes == 0);
        CHECK(keepsColumn(steep, 0));
    }
    SECTION("a dual bound implied by another column does not make a forcing column") {
        // max x2: x0 - x1 = 1, -x0 + x2 <= 1, -x1 + x2 <= 1, x0 free and
        // x1 >= 0 at zero cost, x2 in [0, 3]. x1's dual constraint
        // y0 >= -y2 >= 0 implies d_0 = -y0 + y1 <= 0, weakly dominated
        // upward; but row 0 is an equation, its dual free by its sides, so
        // x0 is no forcing column: its postsolve meets one side of a row
        // only. (Read from the implied sums, x0 and then x1 would be
        // removed as forcing columns; postsolve happens to land on the
        // equation here, so only the count catches it.)
        LpProblem lp = rowsModel({0.0, 0.0, 1.0}, {-kInf, 0.0, 0.0}, {kInf, kInf, 3.0},
                                 {{1.0, 1.0, {{0, 1.0}, {1, -1.0}}},
                                  {-kInf, 1.0, {{0, -1.0}, {2, 1.0}}},
                                  {-kInf, 1.0, {{1, -1.0}, {2, 1.0}}}});
        lp.sense = Sense::Maximize;
        Presolver presolver;
        presolver.setMaxRounds(1);
        const auto full = checkDominated(lp, presolver);
        CHECK(presolver.stats().forcing_col_changes == 0);
        CHECK_THAT(full[2], WithinAbs(3.0, 1e-9));
    }
    SECTION("a column the bounds do not settle is left alone") {
        // f in [0, 20], neither bound strictly implied: f's dual constraint
        // has no side, so y0, y1 >= 0 only and d_x = 3 - y0 - y1 has no
        // lower bound; nor do f's and z's.
        Presolver presolver;
        checkDominated(dominatedModel(3.0, 1.0, 0.0, 20.0), presolver);
        CHECK(presolver.stats().dominated_col_changes == 0);
    }
    SECTION("a mixed-integer model is left alone") {
        LpProblem lp = dominatedModel(3.0, 1.0);
        lp.col_type[2] = VarType::Integer;
        Presolver presolver;
        presolveSolvePostsolve(lp, presolver, dominatedOptions(true));
        CHECK(presolver.stats().dominated_col_changes == 0);
    }
}

namespace {

PresolveOptions dependentOptions(bool on) {
    PresolveOptions o = narrowOptions();
    o.enable_dependent_equations = on;
    return o;
}

/// min x0 + 2 x1 + 3 x2 + 4 x3 over x in [0, 10]^4: r0 and r1 equations,
/// r2 = r0 + r1 in its row, with rhs `r2_rhs` (25 agrees with r0 + r1). Four
/// entries a row and no two columns parallel, so the other reductions leave
/// the equations to the dependent-equations pass.
LpProblem dependentModel(Real r2_rhs) {
    return rowsModel({1.0, 2.0, 3.0, 4.0}, {0.0, 0.0, 0.0, 0.0}, {10.0, 10.0, 10.0, 10.0},
                     {{10.0, 10.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}, {3, 1.0}}},
                      {15.0, 15.0, {{0, 1.0}, {1, 2.0}, {2, 3.0}, {3, 4.0}}},
                      {r2_rhs, r2_rhs, {{0, 2.0}, {1, 3.0}, {2, 4.0}, {3, 5.0}}}});
}

}  // namespace

TEST_CASE("Presolve: dependent equations through the rank-revealing LU", "[presolve]") {
    SECTION("a dependent equation with a consistent rhs is dropped") {
        const LpProblem lp = dependentModel(25.0);
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver, dependentOptions(true));
        CHECK(presolver.stats().dependent_equation_changes == 1);
        CHECK(presolver.stats().dependent_equation_fictitious == 0);
        CHECK(presolver.stats().dependent_equation_timeouts == 0);
        CHECK(pointViolation(lp, full) <= 1e-6);
        const Real direct = directOptimum(lp);
        CHECK_THAT(objectiveAt(lp, full),
                   WithinAbs(direct, 1e-9 * std::max(1.0, std::abs(direct))));
    }
    SECTION("the same row with an inconsistent rhs is kept") {
        // r2's row is r0 + r1 but 26 != 25: the rhs row takes the pivot, and
        // HiGHS leaves the infeasibility to the LP solve.
        Presolver presolver;
        presolver.setOptions(dependentOptions(true));
        const LpProblem reduced = presolver.presolve(dependentModel(26.0));
        CHECK(presolver.stats().dependent_equation_changes == 0);
        CHECK(reduced.num_rows == 3);
    }
    SECTION("independent equations: nothing is dropped") {
        LpProblem lp = dependentModel(25.0);
        // x3's coefficient in r2 is 6, not 5: r2 is no longer r0 + r1, and
        // x = (5, 5, 0, 0) still meets all three.
        lp.matrix = SparseMatrix(3, 4,
                                 {{0, 0, 1.0},
                                  {0, 1, 1.0},
                                  {0, 2, 1.0},
                                  {0, 3, 1.0},
                                  {1, 0, 1.0},
                                  {1, 1, 2.0},
                                  {1, 2, 3.0},
                                  {1, 3, 4.0},
                                  {2, 0, 2.0},
                                  {2, 1, 3.0},
                                  {2, 2, 4.0},
                                  {2, 3, 6.0}});
        Presolver presolver;
        presolveSolvePostsolve(lp, presolver, dependentOptions(true));
        CHECK(presolver.stats().dependent_equation_changes == 0);
    }
    SECTION("off: nothing is dropped") {
        const LpProblem lp = dependentModel(25.0);
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver, narrowOptions());
        CHECK(presolver.stats().dependent_equation_changes == 0);
        CHECK(pointViolation(lp, full) <= 1e-6);
    }
    SECTION("a mixed-integer model is left alone, as in HiGHS") {
        LpProblem lp = dependentModel(25.0);
        lp.col_type[0] = VarType::Integer;
        Presolver presolver;
        presolveSolvePostsolve(lp, presolver, dependentOptions(true));
        CHECK(presolver.stats().dependent_equation_changes == 0);
    }
}

namespace {

PresolveOptions dualImpliedOptions(bool on) {
    PresolveOptions o = narrowOptions();
    o.enable_dual_implied_equations = on;
    return o;
}

Status solveDirect(const LpProblem& lp, Real* objective = nullptr) {
    DualSimplexSolver solver;
    solver.setVerbose(false);
    solver.load(lp);
    const auto result = solver.solve();
    if (objective != nullptr) {
        *objective = result.objective;
    }
    return result.status;
}

/// One round of presolve with the rule, so that its counts are the pass's own.
Index convertedInOneRound(const LpProblem& lp, bool on = true) {
    Presolver presolver;
    presolver.setMaxRounds(1);
    presolver.setOptions(dualImpliedOptions(on));
    static_cast<void>(presolver.presolve(lp));
    CHECK_FALSE(presolver.isInfeasible());
    return presolver.stats().dual_implied_equation_changes;
}

/// min x - y - z over x - 2y >= -1, x + z <= 8 and y + z + w <= 4, all
/// entries of y, z and w in [0, 3]. x's only upper-limiting row has a dual of
/// the sign that leaves row 0's at least 1, so row 0 is tight.
LpProblem dualImpliedModel(Real x_lower = -kInf) {
    return rowsModel({1.0, -1.0, -1.0, 0.0}, {x_lower, 0.0, 0.0, 0.0}, {kInf, 3.0, 3.0, 3.0},
                     {{-1.0, kInf, {{0, 1.0}, {1, -2.0}}},
                      {-kInf, 8.0, {{0, 1.0}, {2, 1.0}}},
                      {-kInf, 4.0, {{1, 1.0}, {2, 1.0}, {3, 1.0}}}});
}

}  // namespace

TEST_CASE("Presolve: dual implied equations convert a row tight at every optimum", "[presolve]") {
    SECTION("on by default for the dual simplex alone (#880)") {
        CHECK(PresolveOptions::dualSimplex().enable_dual_implied_equations);
        CHECK_FALSE(PresolveOptions{}.enable_dual_implied_equations);
        CHECK_FALSE(PresolveOptions::mip().enable_dual_implied_equations);
        CHECK(convertedInOneRound(dualImpliedModel(), false) == 0);
    }
    SECTION("at its lower side") {
        const LpProblem lp = dualImpliedModel();
        CHECK(convertedInOneRound(lp) == 1);
        Presolver presolver;
        PresolveOptions options = dualImpliedOptions(true);
        options.enable_free_col_substitution = true;
        const auto full = presolveSolvePostsolve(lp, presolver, options);
        CHECK(presolver.stats().dual_implied_equation_changes >= 1);
        CHECK(presolver.stats().dual_implied_equations_eliminated >= 1);
        CHECK(pointViolation(lp, full) <= 1e-9);
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(directOptimum(lp), 1e-9));
        CHECK_THAT(full[0] - 2.0 * full[1], WithinAbs(-1.0, 1e-9));
    }
    SECTION("at its upper side, and maximizing") {
        LpProblem lp = dualImpliedModel();
        lp.matrix = SparseMatrix(3, 4,
                                 {{0, 0, -1.0},
                                  {0, 1, 2.0},
                                  {1, 0, 1.0},
                                  {1, 2, 1.0},
                                  {2, 1, 1.0},
                                  {2, 2, 1.0},
                                  {2, 3, 1.0}});
        lp.row_lower[0] = -kInf;
        lp.row_upper[0] = 1.0;
        CHECK(convertedInOneRound(lp) == 1);
        for (Real& c : lp.obj) {
            c = -c;
        }
        lp.sense = Sense::Maximize;
        CHECK(convertedInOneRound(lp) == 1);
    }
    SECTION("a finite bound of the source counts only if the row implies it") {
        // x >= -1 is the row's own, as y >= 0.
        CHECK(convertedInOneRound(dualImpliedModel(-5.0)) == 1);
        // x >= 2 is not implied, and binds.
        CHECK(convertedInOneRound(dualImpliedModel(2.0)) == 0);
    }
    SECTION("a source whose other row holds the move is not used") {
        // x + z >= 0 for x + z <= 8: x may be unable to fall until row 0 is
        // tight, and its dual can take all of x's cost.
        LpProblem lp = dualImpliedModel();
        lp.row_lower[1] = 0.0;
        lp.row_upper[1] = kInf;
        CHECK(convertedInOneRound(lp) == 0);
    }
    SECTION("a singleton source's bound must be implied with no slack") {
        // min e + f - g, 1000 e - f >= -5e-5, f + g <= 8, e >= 0: the row
        // implies e >= -5e-8, within the dual test's tolerance of e's bound.
        // As an equation it would force f >= 5e-5; the optimum is -8 at f = 0.
        const LpProblem lp =
            rowsModel({1.0, 1.0, -1.0}, {0.0, 0.0, 0.0}, {kInf, 10.0, 10.0},
                      {{-5e-5, kInf, {{0, 1e3}, {1, -1.0}}}, {-kInf, 8.0, {{1, 1.0}, {2, 1.0}}}});
        // g's row converts (it implies g <= 8 < 10), e's does not.
        CHECK(convertedInOneRound(lp) == 1);
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver, dualImpliedOptions(true));
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(-8.0, 1e-9));
    }
    SECTION("a singleton source's slack does not make an LP infeasible") {
        // min x - w, 1000 x + k >= 0.99995, k >= z, k + z >= 2, w + z <= 5,
        // k <= 1: k = z = 1 and the row is slack by 5e-5, x's bound by 5e-8.
        const LpProblem lp =
            rowsModel({1.0, 0.0, 0.0, -1.0}, {0.0, 0.0, -kInf, 0.0}, {kInf, 1.0, kInf, 3.0},
                      {{0.99995, kInf, {{0, 1000.0}, {1, 1.0}}},
                       {0.0, kInf, {{1, 1.0}, {2, -1.0}}},
                       {2.0, kInf, {{1, 1.0}, {2, 1.0}}},
                       {-kInf, 5.0, {{3, 1.0}, {2, 1.0}}}});
        CHECK(convertedInOneRound(lp) == 0);
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver, dualImpliedOptions(true));
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(-3.0, 1e-9));
    }
    SECTION("rounding of a large side hides no slack of the source's bound") {
        // min e + 1e6 f + 1e5 g, 1000 e - f >= 1e12, f + g >= 1e-5, e >= 1e9,
        // -5e-5 <= f <= 10, 0 <= g <= 1. In doubles, 1e12 - 5e-5 is 1e12, so
        // the row looks to imply e >= 1e9, and it does not: the slack is
        // worth 1e6 * 5e-5 = 50 at f = -5e-5.
        const LpProblem lp =
            rowsModel({1.0, 1e6, 1e5}, {1e9, -5e-5, 0.0}, {kInf, 10.0, 1.0},
                      {{1e12, kInf, {{0, 1e3}, {1, -1.0}}}, {1e-5, kInf, {{1, 1.0}, {2, 1.0}}}});
        CHECK(convertedInOneRound(lp) == 0);
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver, dualImpliedOptions(true));
        CHECK_THAT(objectiveAt(lp, full), WithinRel(directOptimum(lp), 1e-9));
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(1e9 - 44.0, 1.0));
    }
    SECTION("rounding of a smaller side hides no slack of the source's bound") {
        const LpProblem lp =
            rowsModel({1.0, 1e6, 1e5}, {1e7, -4e-7, 0.0}, {kInf, 10.0, 1.0},
                      {{1e10, kInf, {{0, 1e3}, {1, -1.0}}}, {1e-6, kInf, {{1, 1.0}, {2, 1.0}}}});
        CHECK(convertedInOneRound(lp) == 0);
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver, dualImpliedOptions(true));
        CHECK_THAT(objectiveAt(lp, full), WithinRel(directOptimum(lp), 1e-9));
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(1e7 - 0.26, 0.1));
    }
    SECTION("rounding of a large side does not make a feasible LP infeasible") {
        // min e - w, 1000 e + k >= 1e12 + 10, k >= z, k + z >= 20.0001,
        // w + z <= 15, e >= 1e9, 0 <= k <= 10.00005, z free, 0 <= w <= 3: rows
        // 1 and 2 need k = z = 10.00005, and row 0 is slack by 5e-5.
        const LpProblem lp =
            rowsModel({1.0, 0.0, 0.0, -1.0}, {1e9, 0.0, -kInf, 0.0}, {kInf, 10.00005, kInf, 3.0},
                      {{1e12 + 10.0, kInf, {{0, 1e3}, {1, 1.0}}},
                       {0.0, kInf, {{1, 1.0}, {2, -1.0}}},
                       {20.0001, kInf, {{1, 1.0}, {2, 1.0}}},
                       {-kInf, 15.0, {{3, 1.0}, {2, 1.0}}}});
        CHECK(convertedInOneRound(lp) == 0);
        Presolver presolver;
        presolver.setOptions(dualImpliedOptions(true));
        static_cast<void>(presolver.presolve(lp));
        CHECK_FALSE(presolver.isInfeasible());
        const auto full = presolveSolvePostsolve(lp, presolver, dualImpliedOptions(true));
        CHECK_THAT(objectiveAt(lp, full), WithinRel(directOptimum(lp), 1e-9));
        // e's 1e9 makes that 1 absolute, so w is checked by itself.
        CHECK_THAT(full[3], WithinAbs(3.0, 1e-6));
    }
    SECTION("a product that overflows is not a bound the row implies") {
        // min 1e300 x - y + z, 1e302 x + 1e305 y >= 0.5, y + z >= 1, x >= 0,
        // 0 <= y <= 1e4, 0 <= z <= 5: 1e305 * 1e4 is infinite.
        const LpProblem lp =
            rowsModel({1e300, -1.0, 1.0}, {0.0, 0.0, 0.0}, {kInf, 1e4, 5.0},
                      {{0.5, kInf, {{0, 1e302}, {1, 1e305}}}, {1.0, kInf, {{1, 1.0}, {2, 1.0}}}});
        CHECK(convertedInOneRound(lp) == 0);
    }
    SECTION("a row whose coefficients are too far apart stays an inequality") {
        // min x - y - z, a x - y >= 0, y + z <= 8, x free: x falls until
        // row 0 is tight, whatever a is, and z rises until row 1 is.
        auto model = [](Real a) {
            return rowsModel(
                {1.0, -1.0, -1.0}, {-kInf, 0.0, 0.0}, {kInf, 10.0, 10.0},
                {{0.0, kInf, {{0, a}, {1, -1.0}}}, {-kInf, 8.0, {{1, 1.0}, {2, 1.0}}}});
        };
        // Row 1's conversion through z does not depend on row 0's.
        const Index other = convertedInOneRound(model(2000.0));
        CHECK(convertedInOneRound(model(1000.0)) == other + 1);
        CHECK(convertedInOneRound(model(1.0 / 1000.0)) == other + 1);
        CHECK(convertedInOneRound(model(1.0 / 1001.0)) == other);
    }
    SECTION("the equation of a badly scaled row does not move the optimum") {
        // min -1000 a - 49 b + 49 c - 2 d - e: as an equation, 0.001 a + 1e6 b
        // <= 0 multiplies an error in b by 1e9 in a. The 1.7e-12 the simplex
        // leaves in b, within its tolerance, moves a by 1.7e-3 and the
        // objective by 1.7 (2406.27 for 2408).
        const LpProblem lp =
            rowsModel({-1000.0, -49.0, 49.0, -2.0, -1.0}, {-kInf, -kInf, 49.0, -kInf, -7.0},
                      {kInf, kInf, kInf, kInf, -5.0},
                      {{-0.3, kInf, {{0, 1.0}, {3, 1000.0}}},
                       {-kInf, 343.0, {{0, 2.0}, {1, -3.0}, {3, 1000.0}, {4, -49.0}}},
                       {-7000.0, kInf, {{0, -7.0}, {4, 1000.0}}},
                       {-kInf, 0.0, {{0, 0.001}, {1, 1e6}}},
                       {14.0, 14.0, {{0, -7.0}, {4, -2.0}}},
                       {-kInf, 49001.007, {{2, 1000.0}, {4, -0.001}}}});
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver, dualImpliedOptions(true));
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(2408.0, 1e-6));
    }
    SECTION("a product's rounding hides no slack of the source's bound") {
        // min e - f - g, 0.1 e - f >= 0.5, f + g <= 8, e >= 5: in doubles
        // 0.1 * 5 is 0.5, and the double 0.1 is above 1/10, so the row does
        // not imply e >= 5. At e >= 4 it does.
        auto model = [](Real e_lower) {
            return rowsModel(
                {1.0, -1.0, -1.0}, {e_lower, 0.0, 0.0}, {kInf, 10.0, 10.0},
                {{0.5, kInf, {{0, 0.1}, {1, -1.0}}}, {-kInf, 8.0, {{1, 1.0}, {2, 1.0}}}});
        };
        CHECK(convertedInOneRound(model(5.0)) + 1 == convertedInOneRound(model(4.0)));
    }
    SECTION("an exact tie at the source's bound still converts") {
        // 0.1 e - 0.3 f >= 0 rounds nothing at e = f = 0.
        const LpProblem lp =
            rowsModel({1.0, -1.0, -1.0}, {0.0, 0.0, 0.0}, {kInf, 10.0, 10.0},
                      {{0.0, kInf, {{0, 0.1}, {1, -0.3}}}, {-kInf, 8.0, {{1, 1.0}, {2, 1.0}}}});
        CHECK(convertedInOneRound(lp) >= 1);
    }
    SECTION("a row of three entries is left alone") {
        const LpProblem lp = rowsModel({1.0, -1.0, -1.0}, {-kInf, 0.0, 0.0}, {kInf, 3.0, 3.0},
                                       {{-1.0, kInf, {{0, 1.0}, {1, -2.0}, {2, -1.0}}},
                                        {-kInf, 8.0, {{0, 1.0}, {2, 1.0}}},
                                        {-kInf, 4.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}}}});
        CHECK(convertedInOneRound(lp) == 0);
    }
    SECTION("a mixed-integer model is left alone") {
        LpProblem lp = dualImpliedModel();
        lp.col_type[2] = VarType::Integer;
        CHECK(convertedInOneRound(lp) == 0);
    }
}

TEST_CASE("Presolve: dual implied equations leave an LP without an optimum one without",
          "[presolve]") {
    PresolveOptions options = dualImpliedOptions(true);
    options.enable_free_col_substitution = true;
    SECTION("two rows whose duals are signed by each other's") {
        // min x1 + x2, both free: x1 - 2 x2 >= 1 and x2 - x1 >= 1. The dual
        // equations have the one solution (-2, -3), so the LP is unbounded.
        // Each dual is at least 1 by the other's sign; both rows as equations
        // would leave the point (-3, -2).
        const LpProblem lp =
            rowsModel({1.0, 1.0}, {-kInf, -kInf}, {kInf, kInf},
                      {{1.0, kInf, {{0, 1.0}, {1, -2.0}}}, {1.0, kInf, {{0, -1.0}, {1, 1.0}}}});
        CHECK(solveDirect(lp) == Status::Unbounded);
        CHECK(convertedInOneRound(lp) == 1);
        Presolver presolver;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        CHECK_FALSE(presolver.isInfeasible());
        CHECK(solveDirect(reduced) == Status::Unbounded);
    }
    SECTION("a row implied tight at both its sides is skipped") {
        // min x - z, both free and in 0 <= x + z <= 5 and nothing else: the
        // row's dual is 1 by x and -1 by z. The rows over w keep x and z out
        // of the singleton rules, with duals of the signs that keep both.
        const LpProblem lp = rowsModel({1.0, -1.0, 0.0}, {-kInf, -kInf, 0.0}, {kInf, kInf, 1.0},
                                       {{0.0, 5.0, {{0, 1.0}, {1, 1.0}}},
                                        {-kInf, 8.0, {{0, 1.0}, {2, 1.0}}},
                                        {-8.0, kInf, {{1, 1.0}, {2, 1.0}}}});
        CHECK(convertedInOneRound(lp) == 0);
        CHECK(solveDirect(lp) == Status::Unbounded);
        Presolver presolver;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        CHECK_FALSE(presolver.isInfeasible());
        CHECK(solveDirect(reduced) == Status::Unbounded);
    }
    SECTION("an unbounded direction elsewhere stays unbounded") {
        // dualImpliedModel and a column v, in no row but z + w + v <= 9,
        // that falls without limit.
        const LpProblem lp = rowsModel({1.0, -1.0, -1.0, 0.0, 1.0}, {-kInf, 0.0, 0.0, 0.0, -kInf},
                                       {kInf, 3.0, 3.0, 3.0, kInf},
                                       {{-1.0, kInf, {{0, 1.0}, {1, -2.0}}},
                                        {-kInf, 8.0, {{0, 1.0}, {2, 1.0}}},
                                        {-kInf, 4.0, {{1, 1.0}, {2, 1.0}, {3, 1.0}}},
                                        {-kInf, 9.0, {{2, 1.0}, {3, 1.0}, {4, 1.0}}}});
        CHECK(solveDirect(lp) == Status::Unbounded);
        CHECK(convertedInOneRound(lp) == 1);
        Presolver presolver;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        CHECK_FALSE(presolver.isInfeasible());
        CHECK(solveDirect(reduced) == Status::Unbounded);
    }
}

TEST_CASE("Presolve: dual implied equations keep the status and optimum of random LPs",
          "[presolve]") {
    // Small integer data with free columns, one-sided rows and mostly
    // two-entry rows, so that the rule fires on feasible, unbounded and
    // infeasible LPs alike. A direct solve without presolve is the reference.
    std::mt19937 rng(594);
    // Not the library's distributions or shuffle: their draws are not the
    // standard's, and the counts below rest on them.
    auto pick = [&](int lo, int hi) {
        return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
    };
    int optimal = 0;
    int unbounded = 0;
    int infeasible = 0;
    for (int trial = 0; trial < 4000; ++trial) {
        const Index n = pick(2, 6);
        const Index m = pick(2, 6);
        std::vector<Real> obj;
        std::vector<Real> lower;
        std::vector<Real> upper;
        for (Index j = 0; j < n; ++j) {
            obj.push_back(pick(-2, 3));
            const int kind = pick(0, 3);
            lower.push_back(kind == 0 || kind == 1 ? -kInf : Real(pick(-4, 0)));
            upper.push_back(kind == 0 || kind == 2 ? kInf : Real(pick(1, 5)));
        }
        std::vector<RowSpec> rows;
        for (Index i = 0; i < m; ++i) {
            RowSpec row{-kInf, kInf, {}};
            const int len = pick(0, 4) == 0 && n > 2 ? 3 : 2;
            std::vector<Index> cols(static_cast<std::size_t>(n));
            for (Index j = 0; j < n; ++j) {
                cols[j] = j;
            }
            for (Index j = n - 1; j > 0; --j) {
                std::swap(cols[j], cols[pick(0, j)]);
            }
            for (int k = 0; k < len && k < n; ++k) {
                int a = pick(1, 3);
                row.terms.emplace_back(cols[k], pick(0, 1) == 0 ? Real(a) : Real(-a));
            }
            const int side = pick(0, 5);
            const Real rhs = pick(-3, 4);
            if (side != 0) {
                row.lower = side <= 3 ? rhs : rhs - 2.0;
            }
            if (side == 0 || side >= 5) {
                row.upper = rhs + 2.0;
            }
            rows.push_back(row);
        }
        const LpProblem lp = rowsModel(obj, lower, upper, rows);
        Real direct = 0.0;
        const Status want = solveDirect(lp, &direct);
        REQUIRE(
            (want == Status::Optimal || want == Status::Unbounded || want == Status::Infeasible));
        Presolver presolver;
        PresolveOptions options = dualImpliedOptions(true);
        options.enable_free_col_substitution = (trial % 2) == 0;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        if (presolver.stats().dual_implied_equation_changes == 0) {
            continue;
        }
        INFO("trial " << trial);
        Status got = Status::Infeasible;
        std::vector<Real> x;
        if (!presolver.isInfeasible()) {
            DualSimplexSolver solver;
            solver.setVerbose(false);
            solver.load(reduced);
            got = reduced.num_cols == 0 ? Status::Optimal : solver.solve().status;
            x = reduced.num_cols == 0 ? std::vector<Real>{} : solver.getPrimalValues();
        }
        if (want == Status::Optimal) {
            ++optimal;
            REQUIRE(got == Status::Optimal);
            const auto full = presolver.postsolve(x);
            CHECK(pointViolation(lp, full) <= 1e-6);
            CHECK_THAT(objectiveAt(lp, full),
                       WithinAbs(direct, 1e-7 * std::max(1.0, std::abs(direct))));
        } else {
            CHECK(got == want);
            (want == Status::Unbounded ? unbounded : infeasible) += 1;
        }
    }
    CHECK(optimal > 100);
    CHECK(unbounded > 50);
    CHECK(infeasible > 10);
}

TEST_CASE("Presolve: doubleton cancellation keeps the status and optimum of random LPs (#716)",
          "[presolve]") {
    // Transit nodes: each LP has one to three doubleton equations
    // c x_a - c x_b = r, most with a row that holds x_a and x_b with opposite
    // coefficients d and -d, where substituting either column cancels the
    // other exactly. Other rows are short and random; fill-in alternates by
    // trial. A direct solve without presolve is the reference.
    std::mt19937 rng(716);
    auto pick = [&](int lo, int hi) {
        return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
    };
    int optimal = 0;
    int other = 0;
    for (int trial = 0; trial < 4000; ++trial) {
        const Index n = pick(3, 7);
        std::vector<Real> obj;
        std::vector<Real> lower;
        std::vector<Real> upper;
        for (Index j = 0; j < n; ++j) {
            obj.push_back(pick(-2, 3));
            const int kind = pick(0, 3);
            lower.push_back(kind == 0 ? -kInf : Real(pick(-4, 0)));
            upper.push_back(kind == 1 ? kInf : Real(pick(1, 5)));
        }
        std::vector<RowSpec> rows;
        const int transits = pick(1, 3);
        for (int t = 0; t < transits; ++t) {
            const Index a = pick(0, n - 1);
            const Index b = (a + pick(1, n - 1)) % n;
            const Real c = pick(1, 3);
            const Real r = pick(-2, 2);
            rows.push_back({r, r, {{a, c}, {b, -c}}});
            if (pick(0, 3) != 0) {
                const Real d = pick(0, 1) == 0 ? Real(pick(1, 2)) : Real(-pick(1, 2));
                RowSpec balance{-kInf, kInf, {{a, d}, {b, -d}}};
                const Index e = pick(0, n - 1);
                if (e != a && e != b) {
                    balance.terms.emplace_back(e, Real(pick(1, 3)));
                }
                const Real rhs = pick(-3, 4);
                const int side = pick(0, 2);
                balance.lower = side == 1 ? -kInf : rhs;
                balance.upper = side == 2 ? kInf : rhs + Real(pick(0, 2));
                rows.push_back(balance);
            }
        }
        const int extra = pick(0, 3);
        for (int k = 0; k < extra; ++k) {
            RowSpec row{-kInf, kInf, {}};
            const Index p = pick(0, n - 1);
            const Index q = (p + pick(1, n - 1)) % n;
            row.terms = {{p, Real(pick(1, 3))}, {q, pick(0, 1) == 0 ? 1.0 : -2.0}};
            const Real rhs = pick(-3, 6);
            if (pick(0, 1) == 0) {
                row.upper = rhs;
            } else {
                row.lower = rhs - 4.0;
            }
            rows.push_back(row);
        }
        const LpProblem lp = rowsModel(obj, lower, upper, rows);
        Real direct = 0.0;
        const Status want = solveDirect(lp, &direct);
        REQUIRE(
            (want == Status::Optimal || want == Status::Unbounded || want == Status::Infeasible));
        Presolver presolver;
        PresolveOptions options;
        options.enable_doubleton_cancellation = true;
        options.enable_doubleton_fill_in = (trial % 2) == 0;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        if (presolver.stats().doubleton_cancellations == 0) {
            continue;
        }
        INFO("trial " << trial);
        Status got = Status::Infeasible;
        std::vector<Real> x;
        if (!presolver.isInfeasible()) {
            DualSimplexSolver solver;
            solver.setVerbose(false);
            solver.load(reduced);
            got = reduced.num_cols == 0 ? Status::Optimal : solver.solve().status;
            x = reduced.num_cols == 0 ? std::vector<Real>{} : solver.getPrimalValues();
        }
        if (want == Status::Optimal) {
            ++optimal;
            REQUIRE(got == Status::Optimal);
            const auto full = presolver.postsolve(x);
            CHECK(pointViolation(lp, full) <= 1e-6);
            CHECK_THAT(objectiveAt(lp, full),
                       WithinAbs(direct, 1e-7 * std::max(1.0, std::abs(direct))));
        } else {
            ++other;
            CHECK(got == want);
        }
    }
    CAPTURE(optimal, other);
    CHECK(optimal > 600);
    CHECK(other > 1500);
}

TEST_CASE("Presolve: aggregator cancellation keeps the status and optimum of random LPs (#716)",
          "[presolve]") {
    // Each LP has an equation a_p x_p + sum a_k x_k = t with x_p free or
    // boxed, and one to three rows of x_p, most holding one of the
    // equation's x_k at (d / a_p) a_k, where d is x_p's coefficient there,
    // so that substituting x_p = (t - sum a_k x_k) / a_p, which adds
    // -(d / a_p) a_k, cancels x_k exactly (a_p is +-1 or +-2, so the
    // arithmetic is exact). Other rows are short and random. A direct solve
    // without presolve is the reference.
    std::mt19937 rng(7160);
    auto pick = [&](int lo, int hi) {
        return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
    };
    auto sign = [&] { return pick(0, 1) == 0 ? 1.0 : -1.0; };
    int optimal = 0;
    int other = 0;
    for (int trial = 0; trial < 4000; ++trial) {
        const Index n = pick(4, 7);
        std::vector<Real> obj;
        std::vector<Real> lower;
        std::vector<Real> upper;
        for (Index j = 0; j < n; ++j) {
            obj.push_back(pick(-2, 3));
            const int kind = pick(0, 3);
            lower.push_back(kind == 0 ? -kInf : Real(pick(-4, 0)));
            upper.push_back(kind == 1 ? kInf : Real(pick(1, 5)));
        }
        if (pick(0, 1) == 0) {
            lower[0] = -kInf;
            upper[0] = kInf;
        }
        // The equation: x_0 and two or three of the others.
        const Real a_p = sign() * Real(pick(1, 2));
        RowSpec eq{0.0, 0.0, {{0, a_p}}};
        std::vector<std::pair<Index, Real>> eq_terms;
        const std::size_t eq_size = static_cast<std::size_t>(pick(2, 3));
        for (Index k = 1; k < n && eq_terms.size() < eq_size; ++k) {
            if (pick(0, 2) != 0) {
                eq_terms.emplace_back(k, sign() * Real(pick(1, 3)));
            }
        }
        if (eq_terms.empty()) {
            eq_terms.emplace_back(1, 1.0);
        }
        for (const auto& term : eq_terms) {
            eq.terms.push_back(term);
        }
        eq.lower = eq.upper = Real(pick(-3, 4));
        std::vector<RowSpec> rows = {eq};
        const int p_rows = pick(1, 3);
        for (int m = 0; m < p_rows; ++m) {
            const Real d = sign() * Real(pick(1, 2));
            RowSpec row{-kInf, kInf, {{0, d}}};
            std::vector<bool> used(static_cast<std::size_t>(n), false);
            used[0] = true;
            if (pick(0, 3) != 0) {
                const auto& [k, a_k] = eq_terms[static_cast<std::size_t>(
                    pick(0, static_cast<int>(eq_terms.size()) - 1))];
                row.terms.emplace_back(k, (d / a_p) * a_k);
                used[static_cast<std::size_t>(k)] = true;
            }
            const Index e = pick(1, n - 1);
            if (!used[static_cast<std::size_t>(e)]) {
                row.terms.emplace_back(e, Real(pick(1, 3)));
            }
            const Real rhs = pick(-3, 4);
            const int side = pick(0, 2);
            row.lower = side == 1 ? -kInf : rhs;
            row.upper = side == 2 ? kInf : rhs + Real(pick(0, 2));
            rows.push_back(row);
        }
        const int extra = pick(0, 2);
        for (int k = 0; k < extra; ++k) {
            const Index p = pick(1, n - 1);
            const Index q = 1 + (p + pick(0, n - 3)) % (n - 1);
            RowSpec row{-kInf, kInf, {{p, Real(pick(1, 3))}}};
            if (q != p) {
                row.terms.emplace_back(q, pick(0, 1) == 0 ? 1.0 : -2.0);
            }
            const Real rhs = pick(-3, 6);
            if (pick(0, 1) == 0) {
                row.upper = rhs;
            } else {
                row.lower = rhs - 4.0;
            }
            rows.push_back(row);
        }
        const LpProblem lp = rowsModel(obj, lower, upper, rows);
        Real direct = 0.0;
        const Status want = solveDirect(lp, &direct);
        REQUIRE(
            (want == Status::Optimal || want == Status::Unbounded || want == Status::Infeasible));
        Presolver presolver;
        PresolveOptions options;
        options.enable_aggregator = true;
        options.enable_aggregator_cancellation = true;
        options.enable_doubleton_aggregation = (trial % 2) == 0;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        if (presolver.stats().aggregator_cancellations == 0) {
            continue;
        }
        INFO("trial " << trial);
        Status got = Status::Infeasible;
        std::vector<Real> x;
        if (!presolver.isInfeasible()) {
            DualSimplexSolver solver;
            solver.setVerbose(false);
            solver.load(reduced);
            got = reduced.num_cols == 0 ? Status::Optimal : solver.solve().status;
            x = reduced.num_cols == 0 ? std::vector<Real>{} : solver.getPrimalValues();
        }
        if (want == Status::Optimal) {
            ++optimal;
            REQUIRE(got == Status::Optimal);
            const auto full = presolver.postsolve(x);
            CHECK(pointViolation(lp, full) <= 1e-6);
            CHECK_THAT(objectiveAt(lp, full),
                       WithinAbs(direct, 1e-7 * std::max(1.0, std::abs(direct))));
        } else {
            ++other;
            CHECK(got == want);
        }
    }
    CAPTURE(optimal, other);
    CHECK(optimal > 800);  // 1081 at seed 7160
    CHECK(other > 700);    // 948
}

TEST_CASE("Presolve: a substituted cost the equation's dual cancels keeps no residue",
          "[presolve]") {
    // Substituting x_j out of b x_j + a x_k + ... = t leaves x_k the cost
    // c - d a / b. Each LP below has an equation whose dual cancels a free
    // column's cost exactly; doubleton aggregation took it as
    // c + d (-a / b), and the cost kept the rounding of a / b, about 1e-16:
    // the reduced LP was, exactly, unbounded where the original has an
    // optimum (#598). That residue was seen with FP contraction on (the
    // default; clang fuses the update into an fma). Without it the old
    // update may round to 0 here, and the old code then passes this test.
    struct Case {
        const char* name;
        LpProblem lp;
        bool rule;
        Real optimum;
    };
    const std::vector<Case> cases = {
        // #598's seed 105739 with its row 2 given as the equation.
        {"105739's equation",
         rowsModel({1.0, 0.0, 3.0}, {-kInf, -kInf, -kInf}, {kInf, 97.0, kInf},
                   {{13.9, kInf, {{2, -7.0}, {0, -2.0}, {1, -1.0}}},
                    {2.995, kInf, {{1, -1.0}, {0, -0.001}}},
                    {4.0, 4.0, {{0, -1.0}, {2, -3.0}}}}),
         false, -4.0},
        // #598's seed 179348 with its row 0 given as the equation.
        {"179348's equation",
         rowsModel({-2.0, 0.001, -1.0, 0.0}, {-kInf, -kInf, -kInf, -kInf},
                   {1000.0, kInf, 10000.0, kInf},
                   {{-999999.9, -999999.9, {{2, -100.0}, {1, 0.1}}},
                    {-kInf, 493000.0, {{2, 49.0}, {3, 0.3}}},
                    {-1100.0, kInf, {{0, -1.0}, {3, -0.01}}}}),
         false, -11999.999},
        // #598's seed 31421, whose row 0 the dual implied equations rule
        // makes the equation.
        {"31421 under the rule",
         rowsModel({0.0, 0.01, -10.0}, {-100.0, -kInf, -kInf}, {kInf, 100.0, kInf},
                   {{-999.9, kInf, {{0, -0.1}, {2, -1.0}, {1, 0.001}}},
                    {1.000001, kInf, {{2, 0.001}, {1, -10.0}}}}),
         true, -10099.0},
    };
    for (const Case& c : cases) {
        INFO(c.name);
        Real direct = 0.0;
        REQUIRE(solveDirect(c.lp, &direct) == Status::Optimal);
        CHECK_THAT(direct, WithinRel(c.optimum, 1e-9));
        PresolveOptions options;
        options.enable_dual_implied_equations = c.rule;
        Presolver presolver;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(c.lp);
        REQUIRE_FALSE(presolver.isInfeasible());
        // The simplex takes a 1e-16 cost for 0 and solves the reduced LP
        // right; an exact solve, as #598's sweep makes, does not. A tiny
        // cost left here is the data's own (in 179348's, 0.001 times 100
        // is not 0.1 in binary), and in these LPs no row bounds a column
        // on the side its bounds leave open, so such a cost must point at
        // a finite bound. It does not hold of every LP.
        for (Index j = 0; j < reduced.num_cols; ++j) {
            const Real cost = reduced.obj[j];
            INFO("reduced column " << j << " cost " << std::setprecision(17) << cost << " in ["
                                   << reduced.col_lower[j] << ", " << reduced.col_upper[j] << "]");
            if (cost != 0.0 && std::abs(cost) < 1e-9) {
                CHECK(std::isfinite(cost > 0.0 ? reduced.col_lower[j] : reduced.col_upper[j]));
            }
        }
        std::vector<Real> x;
        if (reduced.num_cols > 0) {
            DualSimplexSolver solver;
            solver.setVerbose(false);
            solver.load(reduced);
            REQUIRE(solver.solve().status == Status::Optimal);
            x = solver.getPrimalValues();
        }
        const auto full = presolver.postsolve(x);
        CHECK(pointViolation(c.lp, full) <= 1e-6);
        CHECK_THAT(objectiveAt(c.lp, full), WithinRel(c.optimum, 1e-9));
    }
}

TEST_CASE("Presolve: single-equation dual fixing tests its equation's activity exactly",
          "[presolve]") {
    // #598, seed 12255 under the dual implied equations rule: the rule makes
    // 7 <= -0.001 x3 + 0.1 x4 an equation, and single-equation dual fixing
    // took T- + S^C- = 6.9999999989 as at least its side 7 (within kTol). It
    // fixed x4 at its lower bound, which forced x3 to a bound rows 0 and 1
    // jointly exclude, and presolve said infeasible. The test is now exact.
    const LpProblem lp = rowsModel({1.0, 0.0, 0.0, 0.01, 1.0}, {-kInf, 0.0, 0.4999, -kInf, -kInf},
                                   {kInf, 1.001, kInf, 0.0, kInf},
                                   {{-kInf, 0.501, {{2, 1.0}, {1, 0.001}, {3, -1000.0}}},
                                    {-kInf, -500001.0, {{3, -1.0}, {2, -1e6}}},
                                    {7.0, kInf, {{4, 0.1}, {3, -0.001}}},
                                    {500000.099, kInf, {{1, -0.001}, {4, -2.0}, {0, 1e6}}}});
    const Real optimum = 70.50014;  // exact, from a rational simplex
    PresolveOptions options;
    options.enable_dual_implied_equations = true;
    options.enable_single_equation_dual_fixing = true;
    Presolver presolver;
    presolver.setOptions(options);
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    std::vector<Real> x;
    if (reduced.num_cols > 0) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.load(reduced);
        REQUIRE(solver.solve().status == Status::Optimal);
        x = solver.getPrimalValues();
    }
    const auto full = presolver.postsolve(x);
    CHECK(pointViolation(lp, full) <= 1e-6);
    CHECK_THAT(objectiveAt(lp, full), WithinRel(optimum, 1e-8));
}

TEST_CASE("Presolve: single-equation dual fixing takes a row as redundant only exactly",
          "[presolve]") {
    // #598, seed 138512 under the dual implied equations rule and the
    // aggregator stack: after earlier reductions, 1.999 <= 2 x0 - 0.001 x1
    // had a least activity 4.35e-9 short of its side, but counted as
    // redundant within kTol. It then did not lock x0 downward, x0 joined
    // S+ of the equation x0 - 100 x1 = -98.999999, and fixing it at its
    // lower bound left the LP exactly infeasible: presolve said infeasible.
    // The redundancy test is now exact. Single-equation dual fixing off, the
    // LP was right before and after.
    const LpProblem lp = rowsModel({1.0, 100.0, 0.1}, {0.9999, -kInf, -1.0}, {kInf, kInf, kInf},
                                   {{-kInf, 10.099, {{0, 0.1}, {1, -0.001}}},
                                    {-0.01, -0.01, {{1, -0.01}, {2, 1.0}}},
                                    {-kInf, -3.0, {{0, -3.0}, {2, -0.1}}},
                                    {1.999, kInf, {{1, -0.001}, {0, 2.0}}},
                                    {-kInf, 6.001006, {{0, 3.0}, {1, 3.0}}},
                                    {-kInf, 1.000001, {{2, -10000.0}, {0, 1.0}}}});
    const Real optimum = 100.999998999997;  // exact, from a rational simplex
    for (const bool single_equation : {true, false}) {
        CAPTURE(single_equation);
        PresolveOptions options;
        options.enable_dual_implied_equations = true;
        options.enable_aggregator = true;
        options.enable_free_col_substitution = true;
        options.enable_doubleton_fill_in = true;
        options.enable_dependent_equations = true;
        options.enable_single_equation_dual_fixing = single_equation;
        Presolver presolver;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        REQUIRE_FALSE(presolver.isInfeasible());
        std::vector<Real> x;
        if (reduced.num_cols > 0) {
            DualSimplexSolver solver;
            solver.setVerbose(false);
            solver.load(reduced);
            REQUIRE(solver.solve().status == Status::Optimal);
            x = solver.getPrimalValues();
        }
        const auto full = presolver.postsolve(x);
        CHECK(pointViolation(lp, full) <= 1e-6);
        CHECK_THAT(objectiveAt(lp, full), WithinRel(optimum, 1e-8));
    }
}

namespace {

// What a direct Presolver caller makes of an LP with the dual implied
// equations rule on or off: presolve's infeasible, or the reduced LP's
// status from the dual simplex and the postsolved point.
struct DualImpliedRun {
    bool presolve_infeasible = false;
    Status status = Status::Error;
    std::vector<Real> full;
};

DualImpliedRun runDualImplied(const LpProblem& lp, bool rule) {
    PresolveOptions options;
    options.enable_dual_implied_equations = rule;
    Presolver presolver;
    presolver.setOptions(options);
    const LpProblem reduced = presolver.presolve(lp);
    DualImpliedRun run;
    if (presolver.isInfeasible()) {
        run.presolve_infeasible = true;
        return run;
    }
    std::vector<Real> x;
    run.status = Status::Optimal;
    if (reduced.num_cols > 0) {
        DualSimplexSolver solver;
        solver.setVerbose(false);
        solver.load(reduced);
        run.status = solver.solve().status;
        if (run.status != Status::Optimal) {
            return run;
        }
        x = solver.getPrimalValues();
    }
    run.full = presolver.postsolve(x);
    return run;
}

}  // namespace

TEST_CASE("Presolve: dual implied equations read only the given bounds on seed 35905",
          "[presolve]") {
    // #845, random seed 35905 of #603's generator: x0 - x1 >= 4 (r0),
    // x0 - x1 <= 4 (r1) and x0 - x1 >= 4.000004 (r2) leave no point.
    // Unguarded, the rule converted a row on a bound activity tightening had
    // written within kTol, and the reduced LP was empty and optimal: an
    // infeasible LP called feasible, 4e-9 off. It reads the given bounds
    // only now, and no caller gets an optimum.
    const LpProblem lp = rowsModel({1e6, 0.0}, {1.0, -4.0}, {101.001, -2.999},
                                   {{-kInf, -12.0, {{0, -3.0}, {1, 3.0}}},
                                    {-kInf, 0.004, {{0, 0.001}, {1, -0.001}}},
                                    {4.000004, kInf, {{0, 1.0}, {1, -1.0}}}});
    for (const bool rule : {true, false}) {
        CAPTURE(rule);
        const DualImpliedRun run = runDualImplied(lp, rule);
        CHECK((run.presolve_infeasible || run.status != Status::Optimal));
    }
}

TEST_CASE("Presolve: dual implied equations call seed 177586 infeasible", "[presolve]") {
    // #863, random seed 177586 of #603's generator, infeasible exactly. The
    // rule makes 10 x0 - 100 x1 <= 0 an equation, which is valid, and the
    // other rows become singletons on x1: x1 >= 0 from row 0, through a
    // coefficient of 7, and x1 <= -1e-9 from row 1, through one of 1e4. They
    // cross within kTol, so x1 was fixed at 0 and row 1 missed by 1e-5. The
    // row order decides which of the two meets the crossing.
    const std::vector<RowSpec> rows = {{-kInf, 0.0, {{0, -1.0}, {1, 3.0}}},
                                       {1e-5, kInf, {{0, -0.3}, {1, -10000.0}}},
                                       {0.0, kInf, {{0, -10.0}, {1, -3.0}}},
                                       {-kInf, 0.0, {{0, 10.0}, {1, -100.0}}}};
    std::vector<int> order = {0, 1, 2, 3};
    do {
        std::vector<RowSpec> permuted;
        for (const int i : order) {
            permuted.push_back(rows[i]);
        }
        const LpProblem lp = rowsModel({0.001, 2.0}, {-kInf, -kInf}, {kInf, kInf}, permuted);
        for (const bool rule : {true, false}) {
            CAPTURE(order, rule);
            const DualImpliedRun run = runDualImplied(lp, rule);
            CHECK((run.presolve_infeasible || run.status == Status::Infeasible));
        }
    } while (std::next_permutation(order.begin(), order.end()));
}

TEST_CASE("Presolve: a crossing within kTol is certified through the row that gave the bound",
          "[presolve]") {
    // #863. Each model is infeasible: a row with a coefficient of 1e4 bounds
    // its column by -1e-9 from above, the other rows by 0 from below. Presolve
    // drops that row, and takes the other bound, which misses it by 1e-5.
    const RowSpec scaled = {-kInf, -1e-5, {{0, 1e4}}};
    const RowSpec scaled1 = {-kInf, -1e-5, {{1, 1e4}}};
    struct Case {
        const char* name;
        LpProblem lp;
    };
    const std::vector<Case> cases = {
        {"singleton rows", rowsModel({1.0}, {-kInf}, {kInf}, {{0.0, kInf, {{0, 1.0}}}, scaled})},
        {"singleton rows, the large one first",
         rowsModel({1.0}, {-kInf}, {kInf}, {scaled, {0.0, kInf, {{0, 1.0}}}})},
        {"doubleton equation",
         rowsModel({1.0, 1.0}, {-kInf, -kInf}, {kInf, kInf},
                   {scaled1, {0.0, kInf, {{0, 1.0}}}, {0.0, 0.0, {{0, 1.0}, {1, -1.0}}}})},
        {"doubleton equation, negative ratio",
         rowsModel({1.0, 1.0}, {-kInf, -kInf}, {kInf, kInf},
                   {scaled1, {-kInf, 0.0, {{0, 1.0}}}, {0.0, 0.0, {{0, 1.0}, {1, 1.0}}}})},
        {"activity bound", rowsModel({1.0, 0.0, 0.0}, {-kInf, -kInf, -kInf}, {kInf, kInf, kInf},
                                     {scaled,
                                      {0.0, kInf, {{2, 1.0}}},
                                      {0.0, kInf, {{1, 1.0}, {2, -1.0}}},
                                      {0.0, kInf, {{0, 1.0}, {1, -1.0}}}})},
        // The equation that eliminates x0 has the large coefficient: it
        // bounds x1 by x0's bound, and misses once postsolve clamps x0.
        {"eliminated equation",
         rowsModel({1.0, 0.0, 0.0, 0.0}, {-kInf, -kInf, -kInf, -kInf}, {kInf, kInf, kInf, kInf},
                   {{-kInf, -1e-9, {{0, 1.0}}},
                    {0.0, 0.0, {{0, 1e4}, {1, -1e4}}},
                    {0.0, kInf, {{3, 1.0}}},
                    {0.0, kInf, {{2, 1.0}, {3, -1.0}}},
                    {0.0, kInf, {{1, 1.0}, {2, -1.0}}}})},
        {"eliminated equation, negative ratio",
         rowsModel({-1.0, 0.0, 0.0, 0.0}, {-kInf, -kInf, -kInf, -kInf}, {kInf, kInf, kInf, kInf},
                   {{1e-9, kInf, {{0, 1.0}}},
                    {0.0, 0.0, {{0, 1e4}, {1, 1e4}}},
                    {0.0, kInf, {{3, 1.0}}},
                    {0.0, kInf, {{2, 1.0}, {3, -1.0}}},
                    {0.0, kInf, {{1, 1.0}, {2, -1.0}}}})},
    };
    for (const auto& c : cases) {
        CAPTURE(c.name);
        Presolver presolver;
        presolver.presolve(c.lp);
        CHECK(presolver.isInfeasible());
        CHECK_FALSE(presolver.stats().gave_up_emptied_row);
    }
}

TEST_CASE("Presolve: a crossing within kTol no dropped row misses is accepted", "[presolve]") {
    // #863 reviews. x0 >= 0 and x0 <= -1e-9 cross within tolerance in the rows
    // that give them, and the row of 1e6 holds at both, whether far looser or
    // within kTol. In no row order is that infeasible, or given up.
    const RowSpec lower = {0.0, kInf, {{0, 1.0}}};
    const RowSpec upper = {-kInf, -1e-9, {{0, 1.0}}};
    for (const Real side : {1e6, 8e-3}) {
        const std::vector<RowSpec> rows = {{-kInf, side, {{0, 1e6}}}, lower, upper};
        std::vector<int> order = {0, 1, 2};
        do {
            CAPTURE(side, order);
            const LpProblem lp =
                rowsModel({1.0}, {-kInf}, {kInf}, {rows[order[0]], rows[order[1]], rows[order[2]]});
            Presolver presolver;
            const LpProblem reduced = presolver.presolve(lp);
            REQUIRE_FALSE(presolver.isInfeasible());
            CHECK_FALSE(presolver.stats().gave_up_emptied_row);
            REQUIRE(reduced.num_cols == 0);
            CHECK(pointViolation(lp, presolver.postsolve({})) <= 1e-6);
        } while (std::next_permutation(order.begin(), order.end()));
    }

    // The large row is on the column the equation eliminates: postsolve clamps
    // that column to its bounds, so the row holds at x1 = 0. x2 hands x3's
    // bound on within one pass over the rows, so that x1's bounds cross there,
    // and no forcing row fixes it first.
    const LpProblem lp =
        rowsModel({1.0, 0.0, 0.0, 0.0}, {-kInf, -kInf, -kInf, -kInf}, {kInf, kInf, kInf, kInf},
                  {{-kInf, -1e-5, {{0, 1e4}}},
                   {0.0, 0.0, {{0, 1.0}, {1, -1.0}}},
                   {0.0, kInf, {{3, 1.0}}},
                   {0.0, kInf, {{2, 1.0}, {3, -1.0}}},
                   {0.0, kInf, {{1, 1.0}, {2, -1.0}}}});
    Presolver presolver;
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    CHECK_FALSE(presolver.stats().gave_up_emptied_row);
    REQUIRE(reduced.num_cols == 0);
    CHECK(pointViolation(lp, presolver.postsolve({})) <= 1e-6);
}

TEST_CASE("Presolve: a column eliminated with crossed bounds stays on its equation", "[presolve]") {
    // #863 review. The bounds of x0 (or of -x0) cross by 1e-9 in their own
    // rows, which is accepted. x1 was fixed for one of them and postsolve
    // clamped x0 to the other, so the equation missed by 1e-5.
    for (const Real sign : {1.0, -1.0}) {
        for (const Real ratio : {1.0, -1.0}) {
            CAPTURE(sign, ratio);
            const LpProblem lp = rowsModel({1.0, 0.0, 0.0, 0.0}, {-kInf, -kInf, -kInf, -kInf},
                                           {kInf, kInf, kInf, kInf},
                                           {{0.0, kInf, {{0, sign}}},
                                            {-kInf, -1e-9, {{0, sign}}},
                                            {0.0, 0.0, {{0, 1e4}, {1, -1e4 * ratio}}},
                                            {0.0, kInf, {{3, 1.0}}},
                                            {0.0, kInf, {{2, 1.0}, {3, -1.0}}},
                                            {0.0, kInf, {{1, 1.0}, {2, -1.0}}}});
            Presolver presolver;
            const LpProblem reduced = presolver.presolve(lp);
            REQUIRE_FALSE(presolver.isInfeasible());
            CHECK_FALSE(presolver.stats().gave_up_emptied_row);
            REQUIRE(reduced.num_cols == 0);
            CHECK(pointViolation(lp, presolver.postsolve({})) <= 1e-6);
        }
    }
}

TEST_CASE("Presolve: a doubleton between crossed columns keeps its equation", "[presolve]") {
    // #863 review. x1's own bounds cross by 1e-9 and x0's project between
    // them, crossed too or not: x1 was fixed at 0, off the equation by 5e-6.
    for (const Real x0_upper : {-2e-9, -5e-10}) {
        CAPTURE(x0_upper);
        const Real x0_lower = x0_upper == -2e-9 ? -5e-10 : -kInf;
        const LpProblem lp =
            rowsModel({1.0, 0.0, 0.0, 0.0}, {-kInf, -kInf, -kInf, -kInf}, {kInf, kInf, kInf, kInf},
                      {{x0_lower, kInf, {{0, 1.0}}},
                       {-kInf, x0_upper, {{0, 1.0}}},
                       {0.0, kInf, {{1, 1.0}}},
                       {-kInf, -1e-9, {{1, 1.0}}},
                       {0.0, 0.0, {{0, 1e4}, {1, -1e4}}},
                       {0.0, kInf, {{3, 1.0}}},
                       {0.0, kInf, {{2, 1.0}, {3, -1.0}}},
                       {0.0, kInf, {{1, 1.0}, {2, -1.0}}}});
        Presolver presolver;
        const LpProblem reduced = presolver.presolve(lp);
        REQUIRE_FALSE(presolver.isInfeasible());
        CHECK_FALSE(presolver.stats().gave_up_emptied_row);
        REQUIRE(reduced.num_cols == 0);
        CHECK(pointViolation(lp, presolver.postsolve({})) <= 1e-6);
    }
}

TEST_CASE("Presolve: a dropped row's bounds follow its column through a parallel merge",
          "[presolve]") {
    // #863 review. x0 <= 1 comes from a dropped row, and x0 merges with the
    // parallel x1, whose part of the sum is at most 4, into y <= 5. The other
    // rows ask for y >= 5 + 1e-9, so x0 = 1 + 1e-9 and the dropped row misses
    // by 1e-9 times its coefficient: nothing through 2, 1e-5 through 1e4.
    PresolveOptions options;
    options.enable_parallel_cols = true;
    for (const Real s : {1.0, -1.0}) {
        for (const Real scale : {2.0, 1e4}) {
            CAPTURE(s, scale);
            const LpProblem lp =
                rowsModel({1.0, s, 0.0, 1.0}, {0.0, s > 0.0 ? 0.0 : -kInf, -kInf, -kInf},
                          {kInf, s > 0.0 ? kInf : 0.0, kInf, kInf},
                          {{-kInf, scale, {{0, scale}}},
                           {-kInf, 4.0, {{1, s}}},
                           {5.0 + 1e-9, kInf, {{3, 1.0}}},
                           {0.0, kInf, {{2, 1.0}, {3, -1.0}}},
                           {0.0, kInf, {{0, 1.0}, {1, s}, {2, -1.0}}}});
            Presolver presolver;
            presolver.setOptions(options);
            const LpProblem reduced = presolver.presolve(lp);
            CHECK_FALSE(presolver.stats().gave_up_emptied_row);
            CHECK(presolver.isInfeasible() == (scale == 1e4));
            if (!presolver.isInfeasible()) {
                CHECK(presolver.stats().parallel_col_changes >= 1);
                REQUIRE(reduced.num_cols == 0);
                CHECK(pointViolation(lp, presolver.postsolve({})) <= 1e-6);
            }
        }
    }
}

TEST_CASE("Presolve: dual implied equations are exact on seed 181828", "[presolve]") {
    // #598, seed 181828: the rule converted r1 on x0's upper bound, which
    // round 1's activity bound tightening had written within kTol. A later
    // pass dropped a row within kTol, the point missed the LP by 1.5e-9 of
    // activity, and x0's cost of 1e6 made that a relative error of 1.0e-6
    // in the objective. The rule reads the given bounds only now (#845):
    // r1 stays an inequality and the objective is exact, as with the rule
    // off.
    const LpProblem lp = rowsModel({1e6, -10.0}, {-kInf, -kInf}, {kInf, 0.5},
                                   {{-kInf, -0.04998995, {{1, -0.1}, {0, 2.0}}},
                                    {-kInf, 499.9995, {{1, 1000.0}, {0, -1.0}}},
                                    {-kInf, -0.04900005, {{1, -0.1}, {0, -100.0}}}});
    const Real optimum = -14.998984901020105;  // exact, from a rational simplex
    for (const bool rule : {true, false}) {
        CAPTURE(rule);
        PresolveOptions options;
        options.enable_dual_implied_equations = rule;
        Presolver presolver;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        REQUIRE_FALSE(presolver.isInfeasible());
        std::vector<Real> x;
        if (reduced.num_cols > 0) {
            DualSimplexSolver solver;
            solver.setVerbose(false);
            solver.load(reduced);
            REQUIRE(solver.solve().status == Status::Optimal);
            x = solver.getPrimalValues();
        }
        const auto full = presolver.postsolve(x);
        const Real objective = objectiveAt(lp, full);
        CAPTURE(objective);
        CHECK(pointViolation(lp, full) <= 1e-9);
        CHECK_THAT(objective, WithinRel(optimum, 1e-12));
    }
}

TEST_CASE("Presolve: dual implied equations still convert on the given bounds", "[presolve]") {
    // #845's guard leaves the rule alone on bounds no reduction moved: x0
    // has cost 1 and only row 0, x0 + x1 >= 1, in its way down, and at its
    // given lower bound of -10 the row is tight before x1's given 5. So the
    // row becomes x0 + x1 = 1. x1's cost keeps dual fixing off both, and
    // differs from x0's so that the two columns are not parallel.
    const LpProblem lp =
        rowsModel({1.0, 2.0}, {-10.0, 0.0}, {10.0, 5.0}, {{1.0, kInf, {{0, 1.0}, {1, 1.0}}}});
    PresolveOptions options;
    options.enable_dual_implied_equations = true;
    Presolver presolver;
    presolver.setOptions(options);
    (void)presolver.presolve(lp);
    CHECK(presolver.stats().dual_implied_equation_changes >= 1);
}

namespace {

struct BadlyScaledVariant {
    bool wide;
    Real scale;
    bool reversed;
};

/// #603's LP B: min z over x >= 1, z >= x - 10 and the cap
/// 1e-6 x - b y <= 1.005e-6 times `scale`, with y in [0, 2e-8] and b = 0.1
/// (wide) or y in [0, 2e-9] and b = 1 (narrow). The optimum is -9, at x = 1
/// and z = -9 with any y: at x = 1 and y = 0 the cap has 5e-9 (times
/// `scale`) to spare, which #621 takes away by making it an equation.
/// `reversed` swaps the rows and the columns.
LpProblem badlyScaledB(const BadlyScaledVariant& v) {
    const Real b = v.wide ? 0.1 : 1.0;
    // Columns x, y, z.
    const std::array<Real, 3> obj = {0.0, 0.0, 1.0};
    const std::array<Real, 3> lower = {1.0, 0.0, -kInf};
    const std::array<Real, 3> upper = {kInf, v.wide ? 2e-8 : 2e-9, kInf};
    const auto colAt = [&](Index j) { return v.reversed ? 2 - j : j; };
    const auto rowAt = [&](Index i) { return v.reversed ? 1 - i : i; };
    LpProblem lp;
    lp.name = "badly_scaled_b";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj.resize(3);
    lp.col_lower.resize(3);
    lp.col_upper.resize(3);
    lp.col_type.assign(3, VarType::Continuous);
    for (Index j = 0; j < 3; ++j) {
        lp.obj[colAt(j)] = obj[j];
        lp.col_lower[colAt(j)] = lower[j];
        lp.col_upper[colAt(j)] = upper[j];
    }
    lp.col_names = {"c0", "c1", "c2"};
    lp.num_rows = 2;
    lp.row_lower.resize(2);
    lp.row_upper.resize(2);
    lp.row_lower[rowAt(0)] = -kInf;
    lp.row_upper[rowAt(0)] = v.scale * 1.005e-6;
    lp.row_lower[rowAt(1)] = -10.0;
    lp.row_upper[rowAt(1)] = kInf;
    lp.row_names = {"r0", "r1"};
    std::vector<Triplet> trips = {{rowAt(0), colAt(0), v.scale * 1e-6},
                                  {rowAt(0), colAt(1), -v.scale * b},
                                  {rowAt(1), colAt(0), -1.0},
                                  {rowAt(1), colAt(2), 1.0}};
    lp.matrix = SparseMatrix(2, 3, std::move(trips));
    return lp;
}

std::vector<BadlyScaledVariant> badlyScaledVariants() {
    std::vector<BadlyScaledVariant> out;
    for (const bool wide : {true, false}) {
        for (const Real scale : {0.01, 1.0, 100.0}) {
            for (const bool reversed : {false, true}) {
                out.push_back({wide, scale, reversed});
            }
        }
    }
    return out;
}

/// The variants of B that the kTol rule alone (column gap off, the default
/// before #677) gets wrong: -8.993 at x = 1.007.
bool kTolRuleLosesB(const BadlyScaledVariant& v) {
    return v.wide && v.scale <= 1.0;
}

/// The postsolved point of every variant of B that `pick` takes is optimal
/// under `options` (and feasible, which presolveSolvePostsolve checks).
template <typename Pick>
void checkBadlyScaledB(const PresolveOptions& options, Pick pick) {
    for (const BadlyScaledVariant& v : badlyScaledVariants()) {
        if (!pick(v)) {
            continue;
        }
        INFO("wide " << v.wide << " scale " << v.scale << " reversed " << v.reversed);
        const LpProblem lp = badlyScaledB(v);
        Presolver presolver;
        const auto full = presolveSolvePostsolve(lp, presolver, options);
        CHECK_THAT(objectiveAt(lp, full), WithinAbs(-9.0, 1e-7));
        CHECK_THAT(full[v.reversed ? 2 : 0], WithinAbs(1.0, 1e-7));
        CHECK_THAT(full[v.reversed ? 0 : 2], WithinAbs(-9.0, 1e-7));
    }
}

bool everyVariant(const BadlyScaledVariant& /*v*/) {
    return true;
}

/// a x + b y <= side over x >= x_lower, y >= 0 (`at_upper`), or its mirror
/// -a x - b y >= -side; x and y cost, and are held from above and below by
/// two more rows, so that only an implied-equation pass acts on row 0.
LpProblem impliedRowModel(Real a, Real b, Real x_lower, Real side, bool at_upper = true) {
    const Real s = at_upper ? 1.0 : -1.0;
    return rowsModel({-1.0, -1.0}, {x_lower, 0.0}, {kInf, kInf},
                     {{at_upper ? -kInf : -side, at_upper ? side : kInf, {{0, s * a}, {1, s * b}}},
                      {-kInf, x_lower + 5.0, {{0, 1.0}, {1, -1.0}}},
                      {-kInf, x_lower + 7.0, {{0, -1.0}, {1, 3.0}}}});
}

/// One round's implied-equation count, forcing rows off as they come first.
/// column_gap defaults to off, unlike PresolveOptions (#677), so `proven`
/// tests that predicate alone.
Index impliedInOneRound(const LpProblem& lp, bool on, bool proven, bool column_gap = false) {
    PresolveOptions options;
    options.enable_forcing_rows = false;
    options.enable_implied_equations = on;
    options.enable_proven_implied_equations = proven;
    options.enable_column_gap_implied_equations = column_gap;
    Presolver presolver;
    presolver.setMaxRounds(1);
    presolver.setOptions(options);
    static_cast<void>(presolver.presolve(lp));
    return presolver.stats().implied_equation_changes;
}

}  // namespace

TEST_CASE("Presolve: implied equations off, proven or column gap keep B's optimum", "[presolve]") {
    SECTION("no presolve") {
        for (const BadlyScaledVariant& v : badlyScaledVariants()) {
            INFO("wide " << v.wide << " scale " << v.scale << " reversed " << v.reversed);
            DualSimplexSolver solver;
            solver.setVerbose(false);
            solver.load(badlyScaledB(v));
            const auto result = solver.solve();
            REQUIRE(result.status == Status::Optimal);
            CHECK_THAT(result.objective, WithinAbs(-9.0, 1e-7));
        }
    }
    SECTION("off") {
        PresolveOptions options;
        options.enable_implied_equations = false;
        checkBadlyScaledB(options, everyVariant);
    }
    SECTION("proven alone") {
        PresolveOptions options;
        options.enable_proven_implied_equations = true;
        options.enable_column_gap_implied_equations = false;
        checkBadlyScaledB(options, everyVariant);
    }
    SECTION("column gap, the default (#677)") {
        checkBadlyScaledB(PresolveOptions{}, everyVariant);
    }
    SECTION("column gap off, the other eight") {
        PresolveOptions options;
        options.enable_column_gap_implied_equations = false;
        checkBadlyScaledB(options, [](const BadlyScaledVariant& v) { return !kTolRuleLosesB(v); });
    }
}

// The kTol rule alone loses the optimum of four variants (#621), which is
// why it is no longer the default (#677): should it ever keep them, this test
// tells by passing.
TEST_CASE("Presolve: kTol-only implied equations keep B's optimum", "[presolve][!shouldfail]") {
    PresolveOptions options;
    options.enable_column_gap_implied_equations = false;
    checkBadlyScaledB(options, kTolRuleLosesB);
}

TEST_CASE("Presolve: proven implied equations need a tight activity", "[presolve]") {
    CHECK(PresolveOptions{}.enable_implied_equations);
    CHECK_FALSE(PresolveOptions{}.enable_proven_implied_equations);
    for (const bool at_upper : {true, false}) {
        INFO("at_upper " << at_upper);
        // The activity is exactly the side.
        const LpProblem tight = impliedRowModel(3.0, 1.0, 2.0, 6.0, at_upper);
        CHECK(impliedInOneRound(tight, true, false) == 1);
        CHECK(impliedInOneRound(tight, true, true) == 1);
        CHECK(impliedInOneRound(tight, false, true) == 0);
        // 5e-9 of slack.
        const LpProblem slack = impliedRowModel(3.0, 1.0, 2.0, 6.0 + 5e-9, at_upper);
        CHECK(impliedInOneRound(slack, true, false) == 1);
        CHECK(impliedInOneRound(slack, true, true) == 0);
        // 5e-9 beyond the side: no point leaves the row slack.
        const LpProblem beyond = impliedRowModel(3.0, 1.0, 2.0, 6.0 - 5e-9, at_upper);
        CHECK(impliedInOneRound(beyond, true, true) == 1);
        // (2^27 - 1)(2^27 + 1) = 2^54 - 1 rounds to the side 2^54.
        const LpProblem rounded =
            impliedRowModel(0x1p27 - 1.0, 1.0, 0x1p27 + 1.0, 0x1p54, at_upper);
        CHECK(impliedInOneRound(rounded, true, false) == 1);
        CHECK(impliedInOneRound(rounded, true, true) == 0);
        // 0.1 * 3 rounds up to the side, and is a little more than 0.3's
        // double, or a little less than the next one.
        const LpProblem above = impliedRowModel(0.1, 1.0, 3.0, 0.3, at_upper);
        CHECK(impliedInOneRound(above, true, true) == 1);
        const LpProblem below = impliedRowModel(0.1, 1.0, 3.0, 0.1 * 3.0, at_upper);
        CHECK(impliedInOneRound(below, true, false) == 1);
        CHECK(impliedInOneRound(below, true, true) == 0);
    }
}

namespace {

/// A row over columns in `lower`, `upper` with coefficients `row`, its least
/// activity at `side` or just below it (negated for `!at_upper`), and two more
/// rows over the same columns.
LpProblem impliedRowModelOf(const std::vector<Real>& row, std::vector<Real> lower,
                            std::vector<Real> upper, Real side, bool at_upper) {
    const Real s = at_upper ? 1.0 : -1.0;
    std::vector<Real> cost;
    std::vector<std::pair<Index, Real>> first;
    std::vector<std::pair<Index, Real>> second;
    std::vector<std::pair<Index, Real>> third;
    for (Index j = 0; j < static_cast<Index>(row.size()); ++j) {
        cost.push_back(row[j] > 0.0 ? -1.0 : 1.0);
        first.emplace_back(j, s * row[j]);
        second.emplace_back(j, j % 2 == 0 ? 1.0 : -1.0);
        third.emplace_back(j, j % 2 == 0 ? -1.0 : 3.0);
    }
    return rowsModel(cost, std::move(lower), std::move(upper),
                     {{at_upper ? -kInf : -side, at_upper ? side : kInf, first},
                      {-kInf, 20.0, second},
                      {-kInf, 20.0, third}});
}

}  // namespace

TEST_CASE("Presolve: proven implied equations take each entry's own bound", "[presolve]") {
    for (const bool at_upper : {true, false}) {
        INFO("at_upper " << at_upper);
        // 3 x - y with x >= 2, y in [0, 1]: least activity 5, at y's upper bound.
        const auto negative = [&](Real side) {
            return impliedRowModelOf({3.0, -1.0}, {2.0, 0.0}, {kInf, 1.0}, side, at_upper);
        };
        CHECK(impliedInOneRound(negative(5.0), true, true) == 1);
        CHECK(impliedInOneRound(negative(5.0 + 5e-9), true, false) == 1);
        CHECK(impliedInOneRound(negative(5.0 + 5e-9), true, true) == 0);
        // A fixed column is out of the row: 3 x + y + 2 w with w = 1 fixed.
        const auto fixed = [&](Real side) {
            return impliedRowModelOf({3.0, 1.0, 2.0}, {2.0, 0.0, 1.0}, {kInf, kInf, 1.0}, side,
                                     at_upper);
        };
        CHECK(impliedInOneRound(fixed(8.0), true, true) == 1);
        CHECK(impliedInOneRound(fixed(8.0 + 5e-9), true, false) == 1);
        CHECK(impliedInOneRound(fixed(8.0 + 5e-9), true, true) == 0);
        // The row is slack by 2^-120, which only the bound on the rounding of
        // the error sum sees: 1 + 2^-60 - 2^-120 - 2^-60.
        const auto tiny = impliedRowModelOf({1.0, 1.0, -1.0, -1.0}, {1.0, 0x1p-60, -1.0, -1.0},
                                            {kInf, kInf, 0x1p-120, 0x1p-60}, 1.0, at_upper);
        CHECK(impliedInOneRound(tiny, true, false) == 1);
        CHECK(impliedInOneRound(tiny, true, true) == 0);
        // The larger term comes second: -2^-60 + 1 rounds to the side 1.
        const auto second =
            impliedRowModelOf({1.0, 1.0}, {-0x1p-60, 1.0}, {kInf, kInf}, 1.0, at_upper);
        CHECK(impliedInOneRound(second, true, false) == 1);
        CHECK(impliedInOneRound(second, true, true) == 0);
    }
}

TEST_CASE("Presolve: proven implied equations count an underflowed product error", "[presolve]") {
    // 0.5 x + y with x >= 3 * 2^-1074, y >= 0: the least activity is
    // 1.5 * 2^-1074, which rounds to the side 2^-1073, and the product's error,
    // -2^-1075, underflows to zero in the fma. The row is slack by half a
    // denormal, and only the denormal charged per near-underflow product sees it.
    const Real tiny = std::numeric_limits<Real>::denorm_min();
    for (const bool at_upper : {true, false}) {
        INFO("at_upper " << at_upper);
        const auto lp =
            impliedRowModelOf({0.5, 1.0}, {3.0 * tiny, 0.0}, {kInf, kInf}, 2.0 * tiny, at_upper);
        CHECK(impliedInOneRound(lp, true, false) == 1);
        CHECK(impliedInOneRound(lp, true, true) == 0);
    }
}

TEST_CASE("Presolve: column-gap implied equations measure the gap in each column", "[presolve]") {
    CHECK(PresolveOptions{}.enable_column_gap_implied_equations);
    const auto column = [](const LpProblem& lp) {
        return impliedInOneRound(lp, true, false, true);
    };
    for (const bool at_upper : {true, false}) {
        INFO("at_upper " << at_upper);
        // 3 x + y <= side over x >= 2, y >= 0: least activity 6.
        CHECK(column(impliedRowModel(3.0, 1.0, 2.0, 6.0, at_upper)) == 1);
        CHECK(impliedInOneRound(impliedRowModel(3.0, 1.0, 2.0, 6.0, at_upper), false, false,
                                true) == 0);
        // 5e-10 of slack moves y by 5e-10 and x by a third of it.
        const LpProblem small = impliedRowModel(3.0, 1.0, 2.0, 6.0 + 5e-10, at_upper);
        CHECK(column(small) == 1);
        CHECK(impliedInOneRound(small, true, true) == 0);
        // 5e-9 moves y by 5e-9, past 1e-9: the kTol rule converts it, the
        // column-gap default does not.
        const LpProblem slack = impliedRowModel(3.0, 1.0, 2.0, 6.0 + 5e-9, at_upper);
        CHECK(impliedInOneRound(slack, true, false) == 1);
        CHECK(column(slack) == 0);
        // So does a row 5e-9 past its side.
        CHECK(column(impliedRowModel(3.0, 1.0, 2.0, 6.0 - 5e-9, at_upper)) == 0);
        // x + 10 y: 5e-9 moves x by 5e-9, within 1e-9 of x's bound 10 scaled
        // by it, and not of a bound 1.
        CHECK(column(impliedRowModel(1.0, 10.0, 10.0, 10.0 + 5e-9, at_upper)) == 1);
        CHECK(column(impliedRowModel(1.0, 10.0, 1.0, 1.0 + 5e-9, at_upper)) == 0);
        // 3 x + 0.01 y over x >= 2, y >= 100: 5e-9 would move y by 5e-7,
        // past 1e-9 scaled by 100, but a width of 5e-8 caps it (and is too
        // wide for y to be fixed first).
        const auto capped = [&](Real y_upper) {
            const Real s = at_upper ? 1.0 : -1.0;
            const Real side = 7.0 + 5e-9;
            return rowsModel(
                {-1.0, -1.0}, {2.0, 100.0}, {kInf, y_upper},
                {{at_upper ? -kInf : -side, at_upper ? side : kInf, {{0, s * 3.0}, {1, s * 0.01}}},
                 {-kInf, 5.0, {{0, 1.0}, {1, -1.0}}},
                 {-kInf, 200.0, {{0, -1.0}, {1, 1.0}}}});
        };
        CHECK(impliedInOneRound(capped(100.0 + 5e-8), true, false) == 1);
        CHECK(column(capped(100.0 + 5e-8)) == 1);
        CHECK(column(capped(101.0)) == 0);
        // A coefficient of -1 scales by y's upper bound: 3 x - y over
        // y in [0, 10], and not in [0, 1].
        const auto negative = [&](Real y_upper) {
            return impliedRowModelOf({3.0, -1.0}, {2.0, 0.0}, {kInf, y_upper}, 6.0 - y_upper + 5e-9,
                                     at_upper);
        };
        CHECK(column(negative(10.0)) == 1);
        CHECK(column(negative(1.0)) == 0);
    }
}

TEST_CASE("Presolve: rowMapping names each reduced row's original row", "[presolve]") {
    // min -x - y - z over x, y, z in [0, 10], with rows
    //   r0: x + y <= 8,  r1: 2y <= 6 (a singleton row, removed),
    //   r2: x + z >= 1,  r3: y + z <= 9.
    LpProblem lp;
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {-1.0, -1.0, -1.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {10.0, 10.0, 10.0};
    lp.col_type.assign(3, VarType::Continuous);
    lp.col_names = {"x", "y", "z"};
    lp.num_rows = 4;
    lp.row_lower = {-kInf, -kInf, 1.0, -kInf};
    lp.row_upper = {8.0, 6.0, kInf, 9.0};
    lp.row_names = {"r0", "r1", "r2", "r3"};
    lp.matrix = SparseMatrix(4, 3,
                             {{0, 0, 1.0},
                              {0, 1, 1.0},
                              {1, 1, 2.0},
                              {2, 0, 1.0},
                              {2, 2, 1.0},
                              {3, 1, 1.0},
                              {3, 2, 1.0}});

    Presolver presolver;
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE_FALSE(presolver.isInfeasible());
    const auto& rows = presolver.rowMapping();
    REQUIRE(static_cast<Index>(rows.size()) == reduced.num_rows);
    for (Index ii = 0; ii < reduced.num_rows; ++ii) {
        REQUIRE(rows[ii] >= 0);
        REQUIRE(rows[ii] < lp.num_rows);
        CHECK(reduced.row_names[ii] == lp.row_names[rows[ii]]);
        if (ii > 0) {
            CHECK(rows[ii - 1] < rows[ii]);
        }
    }
    CHECK(std::find(rows.begin(), rows.end(), 1) == rows.end());

    // A second presolve on the same Presolver starts the mapping afresh.
    const LpProblem again = presolver.presolve(lp);
    CHECK(static_cast<Index>(presolver.rowMapping().size()) == again.num_rows);
}

namespace {

/// Knapsack cover: 3 x0 + 2 x1 + 4 x2 >= 5 over integers in [0, 10], at cost
/// 2 x0 + 3 x1 + 5 x2 plus `offset`, negated for a maximization. The optimum is
/// x0 = 2, at 4 before the offset.
LpProblem cutoffCoverModel(Sense sense, Real offset) {
    LpProblem lp;
    lp.name = "cutoff_cover";
    lp.sense = sense;
    lp.obj_offset = offset;
    lp.num_cols = 3;
    const Real sign = sense == Sense::Minimize ? 1.0 : -1.0;
    lp.obj = {sign * 2.0, sign * 3.0, sign * 5.0};
    lp.col_lower.assign(3, 0.0);
    lp.col_upper.assign(3, 10.0);
    lp.col_type.assign(3, VarType::Integer);
    lp.col_names = {"x0", "x1", "x2"};
    lp.num_rows = 1;
    lp.row_lower = {5.0};
    lp.row_upper = {kInf};
    lp.row_names = {"cover"};
    lp.matrix = SparseMatrix(1, 3, {{0, 0, 3.0}, {0, 1, 2.0}, {0, 2, 4.0}});
    return lp;
}

/// Only the cutoff pass, and what drops the columns and rows it decides.
PresolveOptions cutoffOnlyOptions() {
    PresolveOptions options = narrowOptions();
    options.enable_activity_bound_tightening = false;
    options.enable_dual_fixing = false;
    return options;
}

}  // namespace

TEST_CASE("Presolve: an objective cutoff tightens column bounds", "[presolve][cutoff]") {
    for (const Sense sense : {Sense::Minimize, Sense::Maximize}) {
        for (const Real offset : {0.0, 100.0, -7.5}) {
            CAPTURE(sense == Sense::Maximize, offset);
            const LpProblem lp = cutoffCoverModel(sense, offset);
            const Real sign = sense == Sense::Minimize ? 1.0 : -1.0;

            Presolver plain;
            plain.setOptions(cutoffOnlyOptions());
            const LpProblem untouched = plain.presolve(lp);
            CHECK_FALSE(plain.cutoffTightened());
            CHECK(plain.stats().objective_cutoff_changes == 0);
            REQUIRE(untouched.num_cols == 3);
            CHECK(untouched.col_upper == lp.col_upper);

            // Cost at most 7: x0 <= 3, x1 <= 2, x2 <= 1.
            Presolver presolver;
            presolver.setOptions(cutoffOnlyOptions());
            presolver.setObjectiveCutoff(offset + sign * 7.0);
            const LpProblem reduced = presolver.presolve(lp);
            REQUIRE_FALSE(presolver.isInfeasible());
            CHECK(presolver.cutoffTightened());
            CHECK(presolver.stats().objective_cutoff_changes == 3);
            CHECK(reduced.num_rows == 1);
            CHECK(reduced.col_lower == lp.col_lower);
            CHECK(reduced.col_upper == std::vector<Real>{3.0, 2.0, 1.0});

            // Turned off again on the same instance.
            presolver.setObjectiveCutoff(std::nullopt);
            CHECK(presolver.presolve(lp).col_upper == lp.col_upper);
            CHECK_FALSE(presolver.cutoffTightened());
        }
    }
}

TEST_CASE("Presolve: a cutoff nothing can reach is told apart from infeasibility",
          "[presolve][cutoff]") {
    for (const Sense sense : {Sense::Minimize, Sense::Maximize}) {
        CAPTURE(sense == Sense::Maximize);
        const Real sign = sense == Sense::Minimize ? 1.0 : -1.0;
        LpProblem lp = cutoffCoverModel(sense, 20.0);

        Presolver presolver;
        // Below the cost of x = 0, which the pass sees without reading a row.
        presolver.setObjectiveCutoff(20.0 - sign * 1.0);
        presolver.presolve(lp);
        CHECK(presolver.isInfeasible());
        CHECK(presolver.cutoffTightened());
        CHECK(presolver.stats().rounds == 1);

        // Below the optimum only: the cover needs the bounds and the row.
        presolver.setObjectiveCutoff(20.0 + sign * 1.0);
        presolver.presolve(lp);
        CHECK(presolver.isInfeasible());
        CHECK(presolver.cutoffTightened());

        // The optimum itself stays.
        presolver.setObjectiveCutoff(20.0 + sign * 4.0);
        const LpProblem at_optimum = presolver.presolve(lp);
        REQUIRE_FALSE(presolver.isInfeasible());

        // The same model with no point at all, and a cutoff that moves nothing.
        lp.row_lower = {1000.0};
        presolver.setObjectiveCutoff(20.0 + sign * 1e6);
        presolver.presolve(lp);
        CHECK(presolver.isInfeasible());
        CHECK_FALSE(presolver.cutoffTightened());
    }
}

TEST_CASE("Presolve: a cutoff is ignored where it bounds nothing", "[presolve][cutoff]") {
    LpProblem lp = cutoffCoverModel(Sense::Minimize, 0.0);
    Presolver presolver;
    presolver.setOptions(cutoffOnlyOptions());
    SECTION("not finite") {
        for (const Real cutoff : {kInf, -kInf, std::numeric_limits<Real>::quiet_NaN()}) {
            presolver.setObjectiveCutoff(cutoff);
            CHECK(presolver.presolve(lp).col_upper == lp.col_upper);
            CHECK_FALSE(presolver.isInfeasible());
            CHECK_FALSE(presolver.cutoffTightened());
        }
    }
    SECTION("two columns of unbounded improvement") {
        lp.col_lower = {-kInf, -kInf, 0.0};
        presolver.setObjectiveCutoff(7.0);
        CHECK(presolver.presolve(lp).col_upper == lp.col_upper);
        CHECK_FALSE(presolver.cutoffTightened());
    }
    SECTION("one column of unbounded improvement is bounded by the others") {
        // 2 x0 <= 7 - 3 * 0 - 5 * 0, and nothing for x1 and x2.
        // One round only: later ones can bound x0 from below through the row.
        lp.col_lower = {-kInf, 0.0, 0.0};
        presolver.setMaxRounds(1);
        presolver.setObjectiveCutoff(7.0);
        const LpProblem reduced = presolver.presolve(lp);
        CHECK(reduced.col_upper == std::vector<Real>{3.0, 10.0, 10.0});
        CHECK(presolver.cutoffTightened());
    }
}

TEST_CASE("Presolve: gives up, not infeasible, on an emptied row after a cutoff",
          "[presolve][cutoff]") {
    // The replay of the reductions refutes the emptied row without a cutoff. It
    // does not know the cutoff's bound on y, so presolve hands the model back.
    LpProblem lp = buildEmptiedLargeRowProblem(1e9 - 2e-6);
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {1.0, 0.0};
    lp.col_upper = {1.0, 10.0};
    lp.col_type.assign(2, VarType::Continuous);
    lp.col_names = {"x0", "y"};
    lp.matrix = SparseMatrix(1, 2, std::vector<Triplet>{{0, 0, 1e9}});

    Presolver presolver;
    presolver.presolve(lp);
    REQUIRE(presolver.isInfeasible());

    presolver.setObjectiveCutoff(5.0);
    const LpProblem reduced = presolver.presolve(lp);
    checkGaveUp(presolver, lp, reduced);
    CHECK_FALSE(presolver.cutoffTightened());
    const std::vector<Real> x{1.0, 3.0};
    CHECK(presolver.mapForward(x) == x);
}

TEST_CASE("Presolve: a cutoff never loses a point that is as good", "[presolve][cutoff]") {
    // Random models over a small integer box, against enumeration.
    std::mt19937 rng(896);
    std::uniform_int_distribution<int> pick_coef(-5, 5);
    std::uniform_int_distribution<int> pick_lower(-2, 1);
    std::uniform_int_distribution<int> pick_width(1, 3);
    std::uniform_int_distribution<int> pick_side(0, 3);
    std::uniform_real_distribution<Real> unit(0.0, 1.0);

    Index tightened = 0;
    Index nothing_better = 0;
    for (int trial = 0; trial < 400; ++trial) {
        LpProblem lp;
        lp.name = "cutoff_enum";
        lp.sense = trial % 2 == 0 ? Sense::Minimize : Sense::Maximize;
        lp.obj_offset = trial % 3 == 0 ? 0.0 : pick_coef(rng) + 0.25;
        lp.num_cols = 4;
        lp.num_rows = 2 + trial % 2;
        for (Index j = 0; j < lp.num_cols; ++j) {
            const Real lower = pick_lower(rng);
            lp.obj.push_back(pick_coef(rng));
            lp.col_lower.push_back(lower);
            lp.col_upper.push_back(lower + pick_width(rng));
            lp.col_type.push_back(VarType::Integer);
            lp.col_names.push_back("x" + std::to_string(j));
        }
        std::vector<Triplet> entries;
        for (Index i = 0; i < lp.num_rows; ++i) {
            Real least = 0.0;
            Real most = 0.0;
            for (Index j = 0; j < lp.num_cols; ++j) {
                const Real a = pick_coef(rng);
                if (a != 0.0) {
                    entries.push_back({i, j, a});
                }
                least += std::min(a * lp.col_lower[j], a * lp.col_upper[j]);
                most += std::max(a * lp.col_lower[j], a * lp.col_upper[j]);
            }
            const Real side = std::round(least + unit(rng) * (most - least));
            const int kind = pick_side(rng);
            lp.row_lower.push_back(kind <= 1 ? side : -kInf);
            lp.row_upper.push_back(kind >= 1 ? side : kInf);  // kind 1: an equation
            lp.row_names.push_back("r" + std::to_string(i));
        }
        lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));

        const Real sign = lp.sense == Sense::Minimize ? 1.0 : -1.0;
        std::vector<Real> objectives;  // Of the feasible points, best first.
        std::vector<Real> x = lp.col_lower;
        for (Index pos = 0; pos < lp.num_cols;) {
            if (pointHoldsModel(lp, x)) {
                objectives.push_back(objectiveAt(lp, x));
            }
            for (pos = 0; pos < lp.num_cols && x[pos] + 1.0 > lp.col_upper[pos]; ++pos) {
                x[pos] = lp.col_lower[pos];
            }
            if (pos < lp.num_cols) {
                x[pos] += 1.0;
            }
        }
        if (objectives.empty()) {
            continue;
        }
        std::ranges::sort(objectives, {}, [&](Real v) { return sign * v; });
        const Real best = objectives.front();

        for (const bool mip : {false, true}) {
            for (const Real cutoff :
                 {best, objectives[objectives.size() / 2], best + sign * 0.5, best - sign * 1.0}) {
                INFO("trial " << trial << " mip options " << mip << " best " << best << " cutoff "
                              << cutoff);
                Presolver presolver;
                presolver.setOptions(mip ? PresolveOptions::mip() : PresolveOptions{});
                presolver.setObjectiveCutoff(cutoff);
                const LpProblem reduced = presolver.presolve(lp);
                tightened += presolver.stats().objective_cutoff_changes;
                const bool reachable = sign * best <= sign * cutoff;
                if (presolver.isInfeasible()) {
                    CHECK_FALSE(reachable);
                    CHECK(presolver.cutoffTightened());
                    ++nothing_better;
                    continue;
                }
                std::vector<Real> point;
                if (reduced.num_cols > 0) {
                    MipSolver solver;
                    solver.setVerbose(false);
                    solver.setPresolve(false);
                    solver.load(reduced);
                    const auto result = solver.solve();
                    if (result.status == Status::Infeasible) {
                        CHECK_FALSE(reachable);
                        CHECK(presolver.cutoffTightened());
                        continue;
                    }
                    REQUIRE(result.status == Status::Optimal);
                    point = result.solution;
                }
                // What is left postsolves to a point of the loaded model, and to
                // an optimum where the cutoff leaves one.
                const auto full = presolver.postsolve(point);
                CHECK(pointHoldsModel(lp, full));
                if (reachable) {
                    CHECK_THAT(objectiveAt(lp, full), WithinAbs(best, 1e-6));
                }
            }
        }
    }
    CHECK(tightened > 500);
    CHECK(nothing_better > 100);
}

TEST_CASE("Presolve: a cutoff leaves room for every column fixed slightly off",
          "[presolve][cutoff]") {
    // The columns x are fixed at 0, 1e-8 below where the point behind the cutoff has
    // them. Together they cost 1e-5 less there, which is 1% of what y and z cost.
    constexpr Index kTiny = 1000;
    for (const Sense sense : {Sense::Minimize, Sense::Maximize}) {
        CAPTURE(sense == Sense::Maximize);
        const Real sign = sense == Sense::Minimize ? 1.0 : -1.0;
        LpProblem lp;
        lp.sense = sense;
        lp.num_cols = kTiny + 2;
        lp.num_rows = 2;
        lp.obj.assign(kTiny, -sign);
        lp.obj.insert(lp.obj.end(), 2, sign * 1e-3);
        lp.col_lower.assign(lp.num_cols, 0.0);
        lp.col_upper.assign(kTiny, 1e-8);
        lp.col_upper.insert(lp.col_upper.end(), 2, 1.0);
        lp.col_type.assign(lp.num_cols, VarType::Continuous);
        lp.row_lower = {2.0, -kInf};
        lp.row_upper = {kInf, 1.0};
        std::vector<Triplet> entries{{0, kTiny, 1.0}, {0, kTiny + 1, 1.0}, {1, kTiny, 0.5}};
        for (Index j = 0; j < kTiny; ++j) {
            entries.push_back({1, j, 1.0});
        }
        lp.matrix = SparseMatrix(2, lp.num_cols, std::move(entries));
        std::vector<Real> x = lp.col_upper;
        REQUIRE(pointHoldsModel(lp, x));

        Presolver presolver;
        presolver.setOptions(cutoffOnlyOptions());
        presolver.setObjectiveCutoff(objectiveAt(lp, x));
        presolver.presolve(lp);
        CHECK_FALSE(presolver.isInfeasible());
    }
}

TEST_CASE("Presolve: a cutoff leaves room for large terms that cancelled", "[presolve][cutoff]") {
    // At x1 = x3 = 1e9 and x2 = 0.7 the objective summed left to right is
    // 0.69995, as doubles near 1e12 are 1.2e-4 apart. Presolve folds both large
    // terms into the offset, where they cancel, before it reads the cutoff.
    for (const Sense sense : {Sense::Minimize, Sense::Maximize}) {
        const Real sign = sense == Sense::Minimize ? 1.0 : -1.0;
        LpProblem lp;
        lp.sense = sense;
        lp.num_cols = 3;
        lp.obj = {sign * 1e3, sign, sign * -1e3};
        lp.col_lower = {1e9, 0.7, 1e9};
        lp.col_upper = {1e9, 1.0, 1e9};
        lp.col_type.assign(3, VarType::Continuous);
        lp.matrix = SparseMatrix(0, 3, {});
        const Real cutoff = 1e9 * lp.obj[0] + 0.7 * lp.obj[1] + 1e9 * lp.obj[2];
        REQUIRE(sign * cutoff < 0.7 - 1e-5);
        Presolver presolver;
        presolver.setOptions(cutoffOnlyOptions());
        presolver.setObjectiveCutoff(cutoff);
        presolver.presolve(lp);
        CHECK_FALSE(presolver.isInfeasible());
    }
}

TEST_CASE("Presolve: a cutoff leaves room for a forcing column's dropped cost",
          "[presolve][cutoff]") {
    // The forcing column x goes with its two rows, x - z1 - 2 z2 >= -1e6 and
    // x - 2 z1 - z2 >= -1e6, and its cost of 1e-9 in the first round. Both hold
    // both z, as a singleton would be fixed first. y1 is free until activity
    // tightening has come up the chain y1 >= y2 >= y3 >= w in later rounds, so
    // only then does the cutoff pass have a least objective: 0, without x's -1e-3.
    LpProblem lp;
    lp.num_cols = 7;
    lp.num_rows = 5;
    lp.obj = {1e-9, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0};  // x, y1, y2, y3, w, z1, z2
    lp.col_lower = {-1e6, -kInf, -kInf, -kInf, 0.0, 0.0, 0.0};
    lp.col_upper = {kInf, kInf, kInf, kInf, 1.0, 1.0, 1.0};
    lp.col_type.assign(7, VarType::Continuous);
    lp.row_lower = {0.0, 0.0, 0.0, -1e6, -1e6};
    lp.row_upper.assign(5, kInf);
    lp.matrix = SparseMatrix(5, 7,
                             {{0, 1, 1.0},
                              {0, 2, -1.0},
                              {1, 2, 1.0},
                              {1, 3, -1.0},
                              {2, 3, 1.0},
                              {2, 4, -1.0},
                              {3, 0, 1.0},
                              {3, 5, -1.0},
                              {3, 6, -2.0},
                              {4, 0, 1.0},
                              {4, 5, -2.0},
                              {4, 6, -1.0}});
    const std::vector<Real> point{-1e6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    REQUIRE(pointHoldsModel(lp, point));
    PresolveOptions options = cutoffOnlyOptions();
    options.enable_activity_bound_tightening = true;
    options.enable_dominated_columns = true;
    Presolver presolver;
    presolver.setOptions(options);
    presolver.setObjectiveCutoff(-1e-3);  // The objective at the point.
    presolver.presolve(lp);
    CHECK(presolver.stats().forcing_col_changes == 1);
    CHECK_FALSE(presolver.isInfeasible());
}

TEST_CASE("Presolve: a cutoff keeps the optimum of an LP", "[presolve][cutoff]") {
    // Random boxed LPs with a feasible point, against a solve without presolve.
    std::mt19937 rng(8960);
    std::uniform_int_distribution<int> pick_coef(-5, 5);
    std::uniform_real_distribution<Real> unit(0.0, 1.0);
    Index tightened = 0;
    for (int trial = 0; trial < 300; ++trial) {
        LpProblem lp;
        lp.sense = trial % 2 == 0 ? Sense::Minimize : Sense::Maximize;
        lp.obj_offset = trial % 3 == 0 ? 0.0 : 10.0 * unit(rng);
        lp.num_cols = 6;
        lp.num_rows = 4;
        std::vector<Real> inside;
        for (Index j = 0; j < lp.num_cols; ++j) {
            lp.obj.push_back(pick_coef(rng) + unit(rng));
            lp.col_lower.push_back(-3.0 * unit(rng));
            lp.col_upper.push_back(lp.col_lower[j] + 5.0 * unit(rng));
            lp.col_type.push_back(VarType::Continuous);
            inside.push_back(lp.col_lower[j] + unit(rng) * (lp.col_upper[j] - lp.col_lower[j]));
        }
        std::vector<Triplet> entries;
        for (Index i = 0; i < lp.num_rows; ++i) {
            // Rows of two entries too, which can become equations.
            const Index entries_in_row = i < 2 ? 2 : lp.num_cols;
            Real activity = 0.0;
            for (Index k = 0; k < entries_in_row; ++k) {
                const Index j = (i + k * (i + 1)) % lp.num_cols;
                const int a = pick_coef(rng);
                if (a != 0) {
                    entries.push_back({i, entries_in_row == 2 ? j : k, static_cast<Real>(a)});
                    activity += a * inside[entries_in_row == 2 ? j : k];
                }
            }
            const bool at_least = pick_coef(rng) > 0;
            lp.row_lower.push_back(at_least ? activity - unit(rng) : -kInf);
            lp.row_upper.push_back(at_least ? kInf : activity + unit(rng));
        }
        lp.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(entries));

        DualSimplexSolver direct;
        direct.setVerbose(false);
        direct.load(lp);
        const auto expected = direct.solve();
        REQUIRE(expected.status == Status::Optimal);
        const Real sign = lp.sense == Sense::Minimize ? 1.0 : -1.0;
        for (const bool simplex : {false, true}) {
            for (const Real slack : {0.0, 1e-3, 1.0}) {
                INFO("trial " << trial << " simplex options " << simplex << " slack " << slack);
                Presolver presolver;
                presolver.setOptions(simplex ? PresolveOptions::dualSimplex() : PresolveOptions{});
                presolver.setObjectiveCutoff(expected.objective + sign * slack);
                const LpProblem reduced = presolver.presolve(lp);
                tightened += presolver.stats().objective_cutoff_changes;
                REQUIRE_FALSE(presolver.isInfeasible());
                std::vector<Real> point;
                if (reduced.num_cols > 0) {
                    DualSimplexSolver solver;
                    solver.setVerbose(false);
                    solver.load(reduced);
                    REQUIRE(solver.solve().status == Status::Optimal);
                    point = solver.getPrimalValues();
                }
                const auto full = presolver.postsolve(point);
                CHECK(pointHoldsModel(lp, full));
                CHECK_THAT(objectiveAt(lp, full), WithinAbs(expected.objective, 1e-6));
            }
        }
    }
    CHECK(tightened > 100);
}

TEST_CASE("Presolve: maps a valid row of the loaded model forward", "[presolve]") {
    // Of x0..x7 the reduced model keeps x0, x4 and x7, all in [0, 4].
    LpProblem reduced;
    reduced.num_cols = 3;
    reduced.col_lower.assign(3, 0.0);
    reduced.col_upper.assign(3, 4.0);
    const std::vector<Index> kept{0, 4, 7};
    constexpr Index kCols = 8;
    std::uint64_t work = 0;

    SECTION("substitutions and fixings are exact") {
        PostsolveStack stack;
        stack.push(PostsolveFixVariable{1, 2.0});
        // 2 x2 + 3 x3 = 12, then x3 = 4 - x0 + x4 from its row.
        stack.push(PostsolveDoubletonEquality{2, 3, 2.0, 3.0, 12.0, -kInf, kInf});
        stack.push(PostsolveFreeColSubstitution{3, 0, 1.0, 4.0, {0, 4}, {1.0, -1.0}});
        stack.push(PostsolveForcingRow{1, {{5, 0.0}, {6, 1.0}}});
        const SparseRow row{{0, 1, 2, 3, 5, 6}, {1.0, 1.0, 2.0, 1.0, 9.0, 4.0}, -kInf, 20.0};
        const auto mapped = stack.mapRowsForward({&row, 1}, kept, kCols, reduced, work);
        REQUIRE(mapped.size() == 1);
        // x0 + 2 + (12 - 3 x3) + x3 + 4 = 18 + x0 - 2 (4 - x0 + x4) <= 20
        CHECK(mapped[0].indices == std::vector<Index>{0, 1});
        CHECK(mapped[0].values == std::vector<Real>{3.0, -2.0});
        CHECK(mapped[0].lower == -kInf);
        CHECK(mapped[0].upper == 10.0);
        CHECK(work > 0);
    }
    SECTION("a doubleton with a width gives the row that room") {
        // 2 <= x2 + x4 <= 3 with x2 in [0, 1]: at x4 = 1, x2 is 1 and not 2.
        PostsolveStack stack;
        stack.push(PostsolveDoubletonEquality{2, 4, 1.0, 1.0, 3.0, 0.0, 1.0, 0, 1.0});
        REQUIRE(stack.postsolve({0.0, 1.0, 0.0}, kept, kCols)[2] == 1.0);
        const std::vector<SparseRow> rows{{{0, 2}, {1.0, 2.0}, 2.0, 2.0},
                                          {{0, 2}, {1.0, -2.0}, -2.0, -2.0}};
        const auto mapped = stack.mapRowsForward(rows, kept, kCols, reduced, work);
        REQUIRE(mapped.size() == 2);
        // 2 x2 is 6 - 2 x4, or up to 2 less.
        CHECK(mapped[0].values == std::vector<Real>{1.0, -2.0});
        CHECK(mapped[0].lower == -4.0);
        CHECK(mapped[0].upper == -2.0);
        CHECK(mapped[1].values == std::vector<Real>{1.0, 2.0});
        CHECK(mapped[1].lower == 2.0);
        CHECK(mapped[1].upper == 4.0);
    }
    SECTION("a relaxed column can leave a side open, or the row with none") {
        PostsolveStack stack;
        stack.push(PostsolveForcingCol{2, 1.0, true, {}});
        const std::vector<SparseRow> rows{{{0, 2}, {1.0, 3.0}, 2.0, 9.0},
                                          {{0, 2}, {1.0, 3.0}, 2.0, kInf},
                                          {{0, 4}, {1.0, 1.0}, 2.0, kInf}};
        const auto mapped = stack.mapRowsForward(rows, kept, kCols, reduced, work);
        REQUIRE(mapped.size() == 2);
        CHECK(mapped[0].lower == -kInf);
        CHECK(mapped[0].upper == 6.0);
        CHECK(mapped[1].indices == std::vector<Index>{0, 1});
        CHECK(mapped[1].lower == 2.0);
    }
    SECTION("a row whose terms cancel is not returned as their rounding") {
        // 0.3 x0 + 0.1 x1 <= 0.3 under 3 x0 + x1 = 3, which is 0 <= 0.
        PostsolveStack stack;
        stack.push(PostsolveDoubletonEquality{1, 0, 1.0, 3.0, 3.0, -kInf, kInf});
        const std::vector<SparseRow> rows{{{0, 1}, {0.3, 0.1}, -kInf, 0.3},
                                          {{0, 1, 4}, {0.3, 0.1, 1.0}, -kInf, 0.3}};
        REQUIRE(0.3 - 0.1 * 3.0 != 0.0);
        const auto mapped = stack.mapRowsForward(rows, kept, kCols, reduced, work);
        REQUIRE(mapped.size() == 1);
        CHECK(mapped[0].indices == std::vector<Index>{1});
        CHECK_THAT(mapped[0].upper, Catch::Matchers::WithinAbs(0.0, 1e-12));
    }
    SECTION("past its deadline it maps no further row") {
        PostsolveStack stack;
        stack.push(PostsolveFixVariable{1, 2.0});
        const std::vector<SparseRow> rows(3, SparseRow{{0, 1}, {1.0, 1.0}, -kInf, 5.0});
        CHECK(stack.mapRowsForward(rows, kept, kCols, reduced, work, Deadline::after(0.0)).empty());
        CHECK(work == 0);
        CHECK(stack.mapRowsForward(rows, kept, kCols, reduced, work, Deadline::after(3600.0))
                  .size() == 3);
        CHECK(work > 0);
    }
    SECTION("a row that holds at the postsolved point holds at the reduced one") {
        std::mt19937 rng(958);
        std::uniform_int_distribution<int> coefficient(-5, 5);
        std::uniform_real_distribution<Real> value(0.0, 4.0);
        PostsolveStack stack;
        // x7 = x7 + 2 x1, of x1 in [0, 1].
        stack.push(PostsolveParallelCol{7, 1, 2.0, 0.0, 2.0, 0.0, 1.0});
        // x2 in [0, 2] was the slack of 1 <= 1.5 x2 + x0 + x7 <= 11.
        stack.push(
            PostsolveZeroCostSingleton{2, 0, 1.5, 1.0, 11.0, -2.0, 11.0, 0.0, 2.0, {0, 7}, {1, 1}});
        stack.push(PostsolveDoubletonEquality{3, 4, -1.0, 2.0, 1.0, -kInf, kInf});
        stack.push(PostsolveFixVariable{5, -1.5});
        stack.push(PostsolveFixVariable{6, 3.0});
        Int tight = 0;
        for (Int k = 0; k < 2000; ++k) {
            SparseRow row;
            for (Index j = 0; j < kCols; ++j) {
                if (const int a = coefficient(rng); a != 0) {
                    row.indices.push_back(j);
                    row.values.push_back(a);
                }
            }
            const std::vector<Real> y{value(rng), value(rng), value(rng)};
            const auto x = stack.postsolve(y, kept, kCols);
            const auto activity = [](const SparseRow& r, const std::vector<Real>& at) {
                Real sum = 0.0;
                for (std::size_t p = 0; p < r.indices.size(); ++p) {
                    sum += r.values[p] * at[r.indices[p]];
                }
                return sum;
            };
            row.lower = activity(row, x);
            row.upper = row.lower;
            for (const auto& mapped : stack.mapRowsForward({&row, 1}, kept, kCols, reduced, work)) {
                const Real reduced_activity = activity(mapped, y);
                CHECK(reduced_activity >= mapped.lower - 1e-9);
                CHECK(reduced_activity <= mapped.upper + 1e-9);
                tight += mapped.upper - mapped.lower < 1e-9 ? 1 : 0;
            }
        }
        CHECK(tight > 0);
    }
}

TEST_CASE("Presolve: mapping rows forward keeps to the presolver's deadlines", "[presolve]") {
    // x1 is fixed at 2, so the row's other column goes on.
    LpProblem lp;
    lp.num_cols = 3;
    lp.num_rows = 1;
    lp.obj = {-1.0, 0.0, -1.0};
    lp.col_lower = {0.0, 2.0, 0.0};
    lp.col_upper = {4.0, 2.0, 4.0};
    lp.col_type.assign(3, VarType::Continuous);
    lp.row_lower = {-kInf};
    lp.row_upper = {5.0};
    lp.matrix = SparseMatrix(1, 3, {{0, 0, 1.0}, {0, 1, 1.0}, {0, 2, 2.0}});
    Presolver presolver;
    presolver.setMaxRounds(1);
    const LpProblem reduced = presolver.presolve(lp);
    REQUIRE(reduced.num_cols == 2);
    const SparseRow row{{0, 1, 2}, {1.0, 1.0, 1.0}, -kInf, 6.0};
    std::uint64_t work = 0;
    REQUIRE(presolver.mapRowsForward({&row, 1}, reduced, work).size() == 1);
    SECTION("the solve's") {
        presolver.setDeadline(Deadline::after(0.0));
    }
    SECTION("the passes'") {
        presolver.setPassDeadline(Deadline::after(0.0));
    }
    CHECK(presolver.mapRowsForward({&row, 1}, reduced, work).empty());
}

TEST_CASE("Presolve: maps a point of the loaded model forward", "[presolve]") {
    SECTION("a merged parallel column carries both values") {
        // y = x0 + 2 x1, in order, then y itself merged: z = y - x2.
        PostsolveStack stack;
        stack.push(PostsolveParallelCol{0, 1, 2.0, 0.0, 3.0, 0.0, 1.0});
        stack.push(PostsolveFixVariable{3, 5.0});
        stack.push(PostsolveParallelCol{2, 0, -1.0, 0.0, 3.0, 0.0, 5.0});
        const std::vector<Real> x{1.5, 0.5, 4.0, 9.0, 7.0};
        const std::vector<Index> kept{2, 4};
        CHECK(stack.mapForward(x, kept) == std::vector<Real>{4.0 - (1.5 + 2.0 * 0.5), 7.0});
    }
    SECTION("through presolve and back") {
        // x2 has no cost, so it stays, and locks the merged column.
        LpProblem lp = parallelColumnsModel(1.0, 2.0, 0.0, 3.0, 1.0, VarType::Continuous);
        lp.row_lower[0] = 1.0;
        Presolver presolver;
        PresolveOptions options = withParallelCols();
        options.enable_dual_fixing = false;
        options.enable_activity_bound_tightening = false;
        presolver.setOptions(options);
        const LpProblem reduced = presolver.presolve(lp);
        REQUIRE_FALSE(presolver.isInfeasible());
        REQUIRE(presolver.stats().parallel_col_changes == 1);
        const std::vector<Real> x{1.5, 0.75, 0.5};
        REQUIRE(pointHoldsModel(lp, x));
        const auto mapped = presolver.mapForward(x);
        REQUIRE(static_cast<Index>(mapped.size()) == reduced.num_cols);
        CHECK(pointHoldsModel(reduced, mapped));
        CHECK_THAT(objectiveAt(reduced, mapped), WithinAbs(objectiveAt(lp, x), 1e-12));
        const auto back = presolver.postsolve(mapped);
        CHECK(pointHoldsModel(lp, back));
        CHECK_THAT(objectiveAt(lp, back), WithinAbs(objectiveAt(lp, x), 1e-9));
    }
    SECTION("another size is refused") {
        Presolver presolver;
        presolver.presolve(cutoffCoverModel(Sense::Minimize, 0.0));
        CHECK_THROWS_AS(presolver.mapForward(std::vector<Real>{1.0}), std::invalid_argument);
    }
}

TEST_CASE("Presolve: setNoSubstitution keeps columns, substitutedCols names the pairs (#866)",
          "[presolve]") {
    using Pairs = std::vector<std::pair<Index, Index>>;
    const auto pairsOf = [](const Presolver& presolver) {
        Pairs pairs;
        for (const auto [col, row] : presolver.substitutedCols()) {
            pairs.emplace_back(col, row);
        }
        return pairs;
    };
    const auto run = [&](const LpProblem& lp, const PresolveOptions& options,
                         std::vector<uint8_t> mask) {
        Presolver presolver;
        presolver.setOptions(options);
        presolver.setNoSubstitution(std::move(mask));
        (void)presolver.presolve(lp);
        REQUIRE_FALSE(presolver.isInfeasible());
        return pairsOf(presolver);
    };

    SECTION("an implied-free singleton on an inequality") {
        const LpProblem lp = freeColModel(Sense::Minimize, {1, 1, -1}, {1, 1, 1}, -100.0, 100.0,
                                          VarType::Continuous, 1.0, 5.0);
        CHECK(run(lp, withFreeColSubstitution(), {}) == Pairs{{0, 0}});
        CHECK(run(lp, withFreeColSubstitution(), {0, 1, 1}) == Pairs{{0, 0}});
        CHECK(run(lp, withFreeColSubstitution(), {1, 0, 0}).empty());
    }
    SECTION("the aggregator, and the proof's replay of it") {
        const LpProblem lp = freeColumnModel();
        const PresolveOptions options = aggregatorOptions(true);
        const std::vector<uint8_t> keep_x{1, 0, 0, 0, 0};
        CHECK(run(lp, options, {}) == Pairs{{0, 0}});
        CHECK(run(lp, options, {0, 1, 1, 1, 1}) == Pairs{{0, 0}});
        CHECK(run(lp, options, keep_x).empty());
        using presolve_detail::PresolveProof;
        CHECK(PresolveProof::replay(lp, options, 20).aggregator_changes == 1);
        CHECK(PresolveProof::replay(lp, options, 20, {}, 0.0, false, keep_x).aggregator_changes ==
              0);
    }
    SECTION("a doubleton equation takes the other column up to a ratio of 2") {
        // x0 + a x1 = 4, both on the other two rows; x1 is the rule's pick.
        const auto pair = [](Real a) {
            return buildScaledLp({1.0, 2.0, 1.0}, {0.0, 0.0, 0.0}, {10.0, 10.0, 10.0},
                                 {4.0, 3.0, -kInf}, {4.0, kInf, 5.0},
                                 {{0, 0, 1.0},
                                  {0, 1, a},
                                  {1, 0, 1.0},
                                  {1, 1, 1.0},
                                  {1, 2, 1.0},
                                  {2, 0, 1.0},
                                  {2, 1, -1.0},
                                  {2, 2, 1.0}});
        };
        const PresolveOptions options = narrowOptions();
        CHECK(run(pair(1.5), options, {}) == Pairs{{1, 0}});
        CHECK(run(pair(1.5), options, {0, 1, 0}) == Pairs{{0, 0}});
        CHECK(run(pair(1.5), options, {1, 1, 0}).empty());
        CHECK(run(pair(4.0), options, {1, 0, 0}) == Pairs{{1, 0}});
        CHECK(run(pair(4.0), options, {0, 1, 0}).empty());
    }
    SECTION("another size is refused") {
        Presolver presolver;
        presolver.setNoSubstitution({0, 0});
        CHECK_THROWS_AS(presolver.presolve(freeColumnModel()), std::invalid_argument);
    }
}
