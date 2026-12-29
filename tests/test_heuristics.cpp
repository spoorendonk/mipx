#include "../src/heuristics/central_rounding.h"
#include "mipx/branching.h"
#include "mipx/dual_simplex.h"
#include "mipx/heuristic_runtime.h"
#include "mipx/heuristics.h"
#include "mipx/lp_problem.h"

#include <algorithm>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;

// ---------------------------------------------------------------------------
// Helper: check that a solution is feasible for the given problem.
// ---------------------------------------------------------------------------

static bool isFeasible(const LpProblem& problem, std::span<const Real> sol, Real tol = 1e-6) {
    // Check variable bounds.
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (sol[j] < problem.col_lower[j] - tol)
            return false;
        if (sol[j] > problem.col_upper[j] + tol)
            return false;
    }
    // Check integrality.
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (problem.col_type[j] == VarType::Continuous)
            continue;
        if (!isIntegral(sol[j], tol))
            return false;
    }
    // Check constraints.
    for (Index i = 0; i < problem.num_rows; ++i) {
        auto row = problem.matrix.row(i);
        Real activity = 0.0;
        for (Index k = 0; k < row.size(); ++k) {
            activity += row.values[k] * sol[row.indices[k]];
        }
        if (activity < problem.row_lower[i] - tol)
            return false;
        if (activity > problem.row_upper[i] + tol)
            return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Helper: build a MIP where rounding the LP solution gives a feasible MIP.
// min -x - 2y  s.t. x + y <= 4, x,y >= 0, x,y integer
// LP optimal at (0, 4), already integral => rounding works.
// ---------------------------------------------------------------------------

static LpProblem buildEasyRoundingMip() {
    LpProblem lp;
    lp.name = "easy_rounding";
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

// ---------------------------------------------------------------------------
// Helper: build a MIP where rounding the LP solution is infeasible.
// min -x - 2y  s.t. x + y <= 4.5, x + 2y >= 8, x,y >= 0, x,y integer
// LP relaxation: fractional, rounding likely violates one constraint.
// ---------------------------------------------------------------------------

static LpProblem buildHardRoundingMip() {
    LpProblem lp;
    lp.name = "hard_rounding";
    lp.sense = Sense::Minimize;
    lp.num_cols = 2;
    lp.obj = {-1.0, -2.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {kInf, kInf};
    lp.col_type = {VarType::Integer, VarType::Integer};
    lp.col_names = {"x", "y"};

    // x + y <= 4.5  AND  x + 2y >= 8
    // Feasible integers: (0,4): 0+4=4<=4.5, 0+8=8>=8 => yes
    //                    (1,4): 1+4=5 > 4.5 => no
    // LP relaxation will have fractional solution.
    lp.num_rows = 2;
    lp.row_lower = {-kInf, 8.0};
    lp.row_upper = {4.5, kInf};
    lp.row_names = {"ub", "lb"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
        {1, 0, 1.0},
        {1, 1, 2.0},
    };
    lp.matrix = SparseMatrix(2, 2, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: binary knapsack
// max 6x1 + 5x2 + 4x3  s.t. 3x1 + 2x2 + 2x3 <= 5, x binary
// = min -6x1 -5x2 -4x3
// Optimal: x1=1, x2=1, x3=0, obj=-11
// LP relaxation likely has fractional x3.
// ---------------------------------------------------------------------------

static LpProblem buildKnapsack() {
    LpProblem lp;
    lp.name = "knapsack";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {-6.0, -5.0, -4.0};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Binary};
    lp.col_names = {"x1", "x2", "x3"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {5.0};
    lp.row_names = {"capacity"};

    std::vector<Triplet> trips = {
        {0, 0, 3.0},
        {0, 1, 2.0},
        {0, 2, 2.0},
    };
    lp.matrix = SparseMatrix(1, 3, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: single-integer problem where LP optimum is fractional.
// min -x  s.t. x <= 4.6, x >= 0, x integer
// LP optimum x=4.6; integer optimum x=4.
// ---------------------------------------------------------------------------

static LpProblem buildFractionalSingleIntMip() {
    LpProblem lp;
    lp.name = "single_int_frac";
    lp.sense = Sense::Minimize;
    lp.num_cols = 1;
    lp.obj = {-1.0};
    lp.col_lower = {0.0};
    lp.col_upper = {10.0};
    lp.col_type = {VarType::Integer};
    lp.col_names = {"x"};

    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {4.6};
    lp.row_names = {"ub_x"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
    };
    lp.matrix = SparseMatrix(1, 1, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: set-packing MIP whose first row is a clique x1 + x2 + x3 <= 1.
// min -3x1 - 3x2 - x3 - x4  s.t. x1 + x2 + x3 <= 1, x4 <= 1, all binary.
// Rounding the LP point (0.5, 0.5, 0, *) to nearest would set two members of
// the clique to 1 and violate the packing row.
// ---------------------------------------------------------------------------

static LpProblem buildCliquePackingMip() {
    LpProblem lp;
    lp.name = "clique_packing";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {-3.0, -3.0, -1.0, -1.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Binary, VarType::Binary};
    lp.col_names = {"x1", "x2", "x3", "x4"};

    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {1.0, 1.0};
    lp.row_names = {"pack", "cap_x4"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
        {0, 2, 1.0},
        {1, 3, 1.0},
    };
    lp.matrix = SparseMatrix(2, 4, std::move(trips));
    return lp;
}

// ---------------------------------------------------------------------------
// Helper: MIP with two overlapping cliques sharing x1.
// min -3x1 - 3x2 - x3 - x4
// s.t. x1 + x2 + x3 <= 1, x1 + x4 <= 1, all binary.
// Picking x1 for the first clique must force x4 to 0 in the second.
// ---------------------------------------------------------------------------

static LpProblem buildOverlappingCliqueMip() {
    LpProblem lp;
    lp.name = "overlapping_cliques";
    lp.sense = Sense::Minimize;
    lp.num_cols = 4;
    lp.obj = {-3.0, -3.0, -1.0, -1.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Binary, VarType::Binary};
    lp.col_names = {"x1", "x2", "x3", "x4"};

    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {1.0, 1.0};
    lp.row_names = {"pack1", "pack2"};

    std::vector<Triplet> trips = {
        {0, 0, 1.0}, {0, 1, 1.0}, {0, 2, 1.0}, {1, 0, 1.0}, {1, 3, 1.0},
    };
    lp.matrix = SparseMatrix(2, 4, std::move(trips));
    return lp;
}

// ===========================================================================
// Rounding tests
// ===========================================================================

TEST_CASE("RoundingHeuristic: finds feasible on easy MIP", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);

    auto primals = lp.getPrimalValues();

    RoundingHeuristic rounding;
    auto result = rounding.run(problem, lp, primals, kInf);

    // The LP solution is already integral, so rounding should find it.
    REQUIRE(result.has_value());
    CHECK(isFeasible(problem, result->values));
    CHECK_THAT(result->objective, WithinAbs(-7.0, 1e-6));
}

TEST_CASE("RoundingHeuristic: solution is actually feasible", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);

    auto primals = lp.getPrimalValues();

    RoundingHeuristic rounding;
    auto result = rounding.run(problem, lp, primals, kInf);

    // Whether rounding succeeds or not, if it returns a solution it must be feasible.
    if (result.has_value()) {
        CHECK(isFeasible(problem, result->values));
    }
}

TEST_CASE("RoundingHeuristic: respects incumbent cutoff", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    RoundingHeuristic rounding;
    // Set incumbent to something better than what rounding can find.
    auto result = rounding.run(problem, lp, primals, -100.0);

    // Should not return a solution worse than incumbent.
    CHECK(!result.has_value());
}

// ===========================================================================
// Diving tests
// ===========================================================================

TEST_CASE("FractionalDiving: finds feasible on knapsack", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);

    auto primals = lp.getPrimalValues();

    FractionalDiving diving;
    diving.setMaxDives(50);
    auto result = diving.run(problem, lp, primals, kInf);

    if (result.has_value()) {
        CHECK(isFeasible(problem, result->values));
        // Must be at least as good as -11 (optimal).
        CHECK(result->objective <= -9.0);  // At least a decent solution.
    }
}

TEST_CASE("CoefficientDiving: finds feasible on knapsack", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);

    auto primals = lp.getPrimalValues();

    CoefficientDiving diving;
    diving.setMaxDives(50);
    auto result = diving.run(problem, lp, primals, kInf);

    if (result.has_value()) {
        CHECK(isFeasible(problem, result->values));
        CHECK(result->objective <= -9.0);
    }
}

TEST_CASE("FractionalDiving: LP state restored after dive", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    Real obj_before = lr.objective;

    auto primals = lp.getPrimalValues();

    FractionalDiving diving;
    diving.setMaxDives(20);
    diving.run(problem, lp, primals, kInf);

    // After diving, LP should be restored to its original state.
    // Re-solve to verify.
    auto lr2 = lp.solve();
    REQUIRE(lr2.status == Status::Optimal);
    CHECK_THAT(lr2.objective, WithinAbs(obj_before, 1e-6));
}

namespace {
// FractionalDiving that counts its dive steps: one selectVariable() call per
// step, so the count tells an ended dive from one that backtracks.
class CountingFractionalDiving : public FractionalDiving {
public:
    mutable Int steps = 0;

protected:
    std::pair<Index, Real> selectVariable(const LpProblem& problem, std::span<const Real> primals,
                                          std::span<const Real> obj) const override {
        ++steps;
        return FractionalDiving::selectVariable(problem, primals, obj);
    }
};
}  // namespace

TEST_CASE("FractionalDiving: a TimeLimit LP ends the dive with no solution", "[heuristics]") {
    // #354: once the deadline on the LP has passed, every dive step stops
    // with TimeLimit. That is no result: the dive ends after its first step
    // instead of backtracking, finds nothing, and leaves the LP's bounds as
    // they were.
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    const Real obj_before = lr.objective;
    const auto primals = lp.getPrimalValues();

    auto opts = lp.getOptions();
    const auto saved = opts;
    opts.deadline = Deadline::after(0.0);
    lp.setOptions(opts);

    CountingFractionalDiving diving;
    diving.setMaxDives(50);
    diving.setBacktrackLimit(1000);
    CHECK(!diving.run(problem, lp, primals, kInf).has_value());
    CHECK(diving.steps == 1);

    lp.setOptions(saved);
    auto lr2 = lp.solve();
    REQUIRE(lr2.status == Status::Optimal);
    CHECK_THAT(lr2.objective, WithinAbs(obj_before, 1e-6));
}

TEST_CASE("Diving: respects backtrack limit", "[heuristics]") {
    // Build a problem where diving will hit infeasibility.
    auto problem = buildHardRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    // The LP may or may not be feasible depending on the constraints.
    if (lr.status != Status::Optimal) {
        SKIP("LP relaxation infeasible");
    }

    auto primals = lp.getPrimalValues();

    FractionalDiving diving;
    diving.setMaxDives(50);
    diving.setBacktrackLimit(2);
    // Just verify it doesn't crash/hang.
    auto result = diving.run(problem, lp, primals, kInf);

    if (result.has_value()) {
        CHECK(isFeasible(problem, result->values));
    }
}

// ===========================================================================
// RINS tests
// ===========================================================================

TEST_CASE("RinsHeuristic: requires incumbent solution", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);

    auto primals = lp.getPrimalValues();

    RinsHeuristic rins;
    auto result = rins.run(problem, lp, primals, kInf);

    CHECK(!result.has_value());
    CHECK(rins.lastSkippedNoIncumbent());
    CHECK_FALSE(rins.lastExecutedSolve());
}

TEST_CASE("RinsHeuristic: uses incumbent-agreement fixing", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);

    auto primals = lp.getPrimalValues();

    RinsHeuristic rins;
    rins.setSubproblemIterLimit(100);
    rins.setMinFixedVars(1);
    rins.setMinFixedRate(0.0);

    std::vector<Real> disagree_incumbent = {0.0, 0.0};
    auto no_fix = rins.run(problem, lp, primals, 100.0, disagree_incumbent);
    CHECK(!no_fix.has_value());

    std::vector<Real> agree_incumbent = primals;
    auto result = rins.run(problem, lp, primals, 100.0, agree_incumbent);
    REQUIRE(result.has_value());
    CHECK(isFeasible(problem, result->values));
    CHECK_THAT(result->objective, WithinAbs(-7.0, 1e-6));
}

TEST_CASE("RinsHeuristic: restores node-specific bounds after run", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.setColBounds(0, 0.0, 0.0);  // simulate node-local bound
    auto node_lr = lp.solve();
    REQUIRE(node_lr.status == Status::Optimal);
    Real node_obj_before = node_lr.objective;

    auto primals = lp.getPrimalValues();
    auto incumbent_values = primals;

    RinsHeuristic rins;
    rins.setSubproblemIterLimit(200);
    rins.setMinFixedVars(1);
    rins.setMinFixedRate(0.0);
    auto result = rins.run(problem, lp, primals, 100.0, incumbent_values);
    REQUIRE(result.has_value());
    CHECK(isFeasible(problem, result->values));

    Real lb = -kInf;
    Real ub = kInf;
    lp.getColBounds(0, lb, ub);
    CHECK_THAT(lb, WithinAbs(0.0, 1e-9));
    CHECK_THAT(ub, WithinAbs(0.0, 1e-9));

    auto lr2 = lp.solve();
    REQUIRE(lr2.status == Status::Optimal);
    CHECK_THAT(lr2.objective, WithinAbs(node_obj_before, 1e-6));
}

// ===========================================================================
// RENS + Feasibility Pump tests
// ===========================================================================

TEST_CASE("RensHeuristic: finds feasible on easy MIP", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);

    auto primals = lp.getPrimalValues();

    RensHeuristic rens;
    rens.setSubproblemIterLimit(100);
    rens.setFixTol(1.0);
    rens.setMinFixedVars(1);
    rens.setMinFixedRate(0.0);
    auto result = rens.run(problem, lp, primals, kInf);

    REQUIRE(result.has_value());
    CHECK(isFeasible(problem, result->values));
}

TEST_CASE("RensHeuristic: a TimeLimit subproblem LP yields no solution", "[heuristics]") {
    // #354: the same setup as above finds a solution; with the deadline on
    // the LP passed, the subproblem solve stops with TimeLimit, and RENS
    // reads no candidate from it and restores the LP.
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    const Real obj_before = lr.objective;
    const auto primals = lp.getPrimalValues();

    auto opts = lp.getOptions();
    const auto saved = opts;
    opts.deadline = Deadline::after(0.0);
    lp.setOptions(opts);

    RensHeuristic rens;
    rens.setSubproblemIterLimit(100);
    rens.setFixTol(1.0);
    rens.setMinFixedVars(1);
    rens.setMinFixedRate(0.0);
    CHECK(!rens.run(problem, lp, primals, kInf).has_value());
    CHECK(rens.lastExecutedSolve());
    CHECK(!rens.lastFoundSolution());

    lp.setOptions(saved);
    auto lr2 = lp.solve();
    REQUIRE(lr2.status == Status::Optimal);
    CHECK_THAT(lr2.objective, WithinAbs(obj_before, 1e-6));
}

TEST_CASE("RensHeuristic: skips when too few variables can be fixed", "[heuristics]") {
    auto problem = buildHardRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    if (lr.status != Status::Optimal) {
        SKIP("LP relaxation infeasible");
    }

    auto primals = lp.getPrimalValues();
    RensHeuristic rens;
    rens.setFixTol(1e-8);
    rens.setMinFixedVars(2);
    rens.setMinFixedRate(0.0);
    auto result = rens.run(problem, lp, primals, kInf);
    CHECK(!result.has_value());
    CHECK(rens.lastSkippedFewFixes());
}

TEST_CASE("FeasibilityPumpHeuristic: can produce feasible integer point", "[heuristics]") {
    auto problem = buildFractionalSingleIntMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    FeasibilityPumpHeuristic fp;
    fp.setMaxIterations(8);
    fp.setSubproblemIterLimit(60);
    auto result = fp.run(problem, lp, primals, kInf);

    REQUIRE(result.has_value());
    CHECK(isFeasible(problem, result->values));
}

TEST_CASE("FeasibilityPumpHeuristic: LP state restored after run", "[heuristics]") {
    auto problem = buildFractionalSingleIntMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    Real obj_before = lr.objective;
    auto primals = lp.getPrimalValues();

    FeasibilityPumpHeuristic fp;
    fp.setMaxIterations(6);
    fp.setSubproblemIterLimit(40);
    fp.run(problem, lp, primals, kInf);

    auto lr2 = lp.solve();
    REQUIRE(lr2.status == Status::Optimal);
    CHECK_THAT(lr2.objective, WithinAbs(obj_before, 1e-6));
}

TEST_CASE("AuxObjectiveHeuristic: can produce feasible integer point", "[heuristics]") {
    auto problem = buildFractionalSingleIntMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    AuxObjectiveHeuristic aux;
    aux.setSubproblemIterLimit(40);
    std::vector<Real> incumbent_values = {4.0};
    auto result = aux.run(problem, lp, primals, 100.0, incumbent_values);

    REQUIRE(result.has_value());
    CHECK(isFeasible(problem, result->values));
}

TEST_CASE("AuxObjectiveHeuristic: LP state restored after run", "[heuristics]") {
    auto problem = buildFractionalSingleIntMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    Real obj_before = lr.objective;
    auto primals = lp.getPrimalValues();

    AuxObjectiveHeuristic aux;
    aux.setSubproblemIterLimit(40);
    (void)aux.run(problem, lp, primals, kInf);

    auto lr2 = lp.solve();
    REQUIRE(lr2.status == Status::Optimal);
    CHECK_THAT(lr2.objective, WithinAbs(obj_before, 1e-6));
}

TEST_CASE("ZeroObjectiveHeuristic: can produce feasible integer point", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    ZeroObjectiveHeuristic zeroobj;
    zeroobj.setSubproblemIterLimit(30);
    auto result = zeroobj.run(problem, lp, primals, 100.0);

    REQUIRE(result.has_value());
    CHECK(isFeasible(problem, result->values));
}

TEST_CASE("ZeroObjectiveHeuristic: LP state restored after run", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    Real obj_before = lr.objective;
    auto primals = lp.getPrimalValues();

    ZeroObjectiveHeuristic zeroobj;
    zeroobj.setSubproblemIterLimit(30);
    (void)zeroobj.run(problem, lp, primals, 100.0);

    auto lr2 = lp.solve();
    REQUIRE(lr2.status == Status::Optimal);
    CHECK_THAT(lr2.objective, WithinAbs(obj_before, 1e-6));
}

TEST_CASE("LocalBranchingHeuristic: improves incumbent in binary neighborhood", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    LocalBranchingHeuristic lb;
    lb.setSubproblemIterLimit(100);
    lb.setNeighborhoodSize(1);
    lb.setMinBinaryVars(1);
    std::vector<Real> incumbent_values = {1.0, 0.0, 0.0};
    auto result = lb.run(problem, lp, primals, -6.0, incumbent_values);

    REQUIRE(result.has_value());
    CHECK(isFeasible(problem, result->values));
    CHECK(result->objective < -6.0);
}

TEST_CASE("LocalBranchingHeuristic: restores LP state after run", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    Real obj_before = lr.objective;
    auto primals = lp.getPrimalValues();

    LocalBranchingHeuristic lb;
    lb.setSubproblemIterLimit(50);
    lb.setNeighborhoodSize(1);
    lb.setMinBinaryVars(1);
    std::vector<Real> incumbent_values = {1.0, 0.0, 0.0};
    (void)lb.run(problem, lp, primals, -6.0, incumbent_values);

    auto lr2 = lp.solve();
    REQUIRE(lr2.status == Status::Optimal);
    CHECK_THAT(lr2.objective, WithinAbs(obj_before, 1e-6));
}

TEST_CASE("LocalBranchingHeuristic: larger neighborhoods can unlock improvements", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    std::vector<Real> incumbent_values = {1.0, 0.0, 1.0};
    const Real incumbent_obj = -10.0;

    LocalBranchingHeuristic lb_small;
    lb_small.setSubproblemIterLimit(80);
    lb_small.setNeighborhoodSize(1);
    lb_small.setMinBinaryVars(1);
    auto small = lb_small.run(problem, lp, primals, incumbent_obj, incumbent_values);
    CHECK_FALSE(lb_small.lastSkippedNoIncumbent());

    LocalBranchingHeuristic lb_large;
    lb_large.setSubproblemIterLimit(80);
    lb_large.setNeighborhoodSize(2);
    lb_large.setMinBinaryVars(1);
    auto large = lb_large.run(problem, lp, primals, incumbent_obj, incumbent_values);
    CHECK(lb_large.lastExecutedSolve());
    if (large.has_value()) {
        CHECK(isFeasible(problem, large->values));
        CHECK(large->objective < incumbent_obj);
    } else if (small.has_value()) {
        CHECK(small->objective <= incumbent_obj + 1e-6);
    }
}

TEST_CASE("HeuristicBudgetManager: frequency grows on misses", "[heuristics]") {
    HeuristicBudgetManager budget;
    budget.setBaseTreeFrequency(10);
    budget.setMaxFrequencyScale(8);

    CHECK(budget.currentTreeFrequency() == 10);

    budget.recordHeuristicCall(0, 1.0, false);
    CHECK(budget.currentTreeFrequency() == 20);

    budget.recordHeuristicCall(20, 1.0, false);
    CHECK(budget.currentTreeFrequency() >= 20);

    budget.recordHeuristicCall(40, 1.0, true);
    CHECK(budget.currentTreeFrequency() == 20);
}

TEST_CASE("HeuristicBudgetManager: work-share gate and node gate", "[heuristics]") {
    HeuristicBudgetManager budget;
    budget.setBaseTreeFrequency(5);
    budget.setMaxWorkShare(0.10);

    CHECK(budget.allowRootHeuristic(0.0));
    CHECK(budget.allowTreeHeuristic(0, 100.0));

    budget.recordHeuristicCall(0, 6.0, false);
    CHECK_FALSE(budget.allowRootHeuristic(50.0));
    CHECK(budget.allowRootHeuristic(100.0));

    CHECK_FALSE(budget.allowTreeHeuristic(9, 100.0));
    CHECK(budget.allowTreeHeuristic(10, 100.0));
}

// ===========================================================================
// HeuristicScheduler tests
// ===========================================================================

TEST_CASE("HeuristicScheduler: triggers at correct points", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    HeuristicScheduler scheduler;

    // Add rounding at root only.
    scheduler.addHeuristic(std::make_unique<RoundingHeuristic>(), HeuristicTiming::Root);

    CHECK(scheduler.numHeuristics() == 1);

    // Should run at node 0 (root).
    auto r0 = scheduler.run(problem, lp, primals, kInf, 0);
    CHECK(r0.has_value());

    // Should NOT run at node 5.
    auto r5 = scheduler.run(problem, lp, primals, kInf, 5);
    CHECK(!r5.has_value());
}

TEST_CASE("HeuristicScheduler: periodic timing", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    HeuristicScheduler scheduler;
    scheduler.addHeuristic(std::make_unique<RoundingHeuristic>(), HeuristicTiming::Periodic, 5);

    // Should run at: 0, 5, 10, 15, ...
    auto r0 = scheduler.run(problem, lp, primals, kInf, 0);
    CHECK(r0.has_value());

    auto r3 = scheduler.run(problem, lp, primals, kInf, 3);
    CHECK(!r3.has_value());

    auto r5 = scheduler.run(problem, lp, primals, kInf, 5);
    CHECK(r5.has_value());
}

TEST_CASE("HeuristicScheduler: every-node timing", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    HeuristicScheduler scheduler;
    scheduler.addHeuristic(std::make_unique<RoundingHeuristic>(), HeuristicTiming::EveryNode);

    // Should run at every node.
    for (Int n = 0; n < 5; ++n) {
        auto r = scheduler.run(problem, lp, primals, kInf, n);
        CHECK(r.has_value());
    }

    CHECK(scheduler.totalSolutionsFound() == 5);
}

TEST_CASE("HeuristicScheduler: multiple heuristics, best solution wins", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    HeuristicScheduler scheduler;
    scheduler.addHeuristic(std::make_unique<RoundingHeuristic>(), HeuristicTiming::Root);
    scheduler.addHeuristic(std::make_unique<FractionalDiving>(), HeuristicTiming::Root);

    CHECK(scheduler.numHeuristics() == 2);

    auto result = scheduler.run(problem, lp, primals, kInf, 0);

    if (result.has_value()) {
        CHECK(isFeasible(problem, result->values));
    }
}

TEST_CASE("SolutionPool: keeps best incumbent", "[heuristics][runtime]") {
    SolutionPool pool(Sense::Minimize);
    CHECK_FALSE(pool.hasSolution());

    CHECK(pool.submit({{1.0}, 5.0}, "h1", 0));
    CHECK_FALSE(pool.submit({{2.0}, 6.0}, "h2", 1));
    CHECK(pool.submit({{3.0}, 4.0}, "h3", 2));

    REQUIRE(pool.hasSolution());
    auto best = pool.bestSolution();
    REQUIRE(best.has_value());
    CHECK_THAT(best->objective, WithinAbs(4.0, 1e-9));
    REQUIRE(best->values.size() == 1);
    CHECK_THAT(best->values[0], WithinAbs(3.0, 1e-9));
}

TEST_CASE("SolutionPool: concurrent submits preserve best solution", "[heuristics][runtime]") {
    SolutionPool pool(Sense::Minimize);
    constexpr Int kThreads = 8;
    constexpr Int kPerThread = 128;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);

    for (Int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&pool, t]() {
            for (Int i = 0; i < kPerThread; ++i) {
                const Real obj = 10'000.0 - static_cast<Real>(t * kPerThread + i);
                pool.submit({{obj}, obj}, "stress", t);
            }
        });
    }
    for (auto& w : workers)
        w.join();

    const Real expected =
        10'000.0 - static_cast<Real>((kThreads - 1) * kPerThread + (kPerThread - 1));
    auto best = pool.bestSolution();
    REQUIRE(best.has_value());
    CHECK_THAT(best->objective, WithinAbs(expected, 1e-9));
    REQUIRE(best->values.size() == 1);
    CHECK_THAT(best->values[0], WithinAbs(expected, 1e-9));
}

TEST_CASE("HeuristicRuntime: finish triggers callback", "[heuristics][runtime]") {
    struct Callback final : public HeuristicCallback {
        Int finish_calls = 0;
        HeuristicRuntimeStats last_stats{};

        void onFinish(const HeuristicRuntimeStats& stats) override {
            ++finish_calls;
            last_stats = stats;
        }
    };

    HeuristicRuntime runtime;
    Callback callback;
    runtime.setCallback(&callback);
    runtime.finish();

    CHECK(callback.finish_calls == 1);
    CHECK(callback.last_stats.calls == 0);
    CHECK(callback.last_stats.improvements == 0);
}

TEST_CASE("RestartStrategyEngine: seed controls opportunistic sequence", "[heuristics][runtime]") {
    RestartStrategyEngine a(42);
    RestartStrategyEngine b(42);
    RestartStrategyEngine c(99);

    bool differs_from_other_seed = false;
    for (Int epoch = 0; epoch < 32; ++epoch) {
        const Int stagnation = epoch / 3;
        CHECK(a.choose(HeuristicRuntimeMode::Opportunistic, epoch, stagnation) ==
              b.choose(HeuristicRuntimeMode::Opportunistic, epoch, stagnation));
        if (a.choose(HeuristicRuntimeMode::Opportunistic, epoch, stagnation) !=
            c.choose(HeuristicRuntimeMode::Opportunistic, epoch, stagnation)) {
            differs_from_other_seed = true;
        }
    }
    CHECK(differs_from_other_seed);
}

// ===========================================================================
// FeasibilityJump tests
// ===========================================================================

TEST_CASE("FeasibilityJumpHeuristic: finds feasible on easy MIP", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    FeasibilityJumpHeuristic fj;
    fj.setMaxIterations(200);
    fj.setMaxRestarts(2);
    auto result = fj.run(problem, lp, primals, kInf);

    REQUIRE(result.has_value());
    CHECK(isFeasible(problem, result->values));
}

TEST_CASE("FeasibilityJumpHeuristic: finds feasible on knapsack", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    FeasibilityJumpHeuristic fj;
    fj.setMaxIterations(500);
    fj.setMaxRestarts(4);
    auto result = fj.run(problem, lp, primals, kInf);

    if (result.has_value()) {
        CHECK(isFeasible(problem, result->values));
    }
}

// FeasibilityJumpHeuristic written plainly, as a reference: activities and
// violations recomputed in every iteration. One restart, no incumbent.
std::optional<std::vector<Real>> plainFeasibilityJump(const LpProblem& p, std::vector<Real> x,
                                                      Int iterations) {
    const auto violation = [&](Index i, Real act) {
        if (act < p.row_lower[i] - 1e-6) {
            return p.row_lower[i] - act;
        }
        return act > p.row_upper[i] + 1e-6 ? act - p.row_upper[i] : 0.0;
    };
    std::vector<Real> weight(static_cast<std::size_t>(p.num_rows), 1.0);
    std::vector<Int> taboo(static_cast<std::size_t>(p.num_cols), -1);
    for (Index j = 0; j < p.num_cols; ++j) {
        if (p.col_type[j] != VarType::Continuous) {
            x[j] = std::clamp(std::round(x[j]), p.col_lower[j], p.col_upper[j]);
        }
    }
    for (Int iter = 0; iter < iterations; ++iter) {
        std::vector<Real> act(static_cast<std::size_t>(p.num_rows), 0.0);
        Real total = 0.0;
        for (Index i = 0; i < p.num_rows; ++i) {
            const auto row = p.matrix.row(i);
            for (Index k = 0; k < row.size(); ++k) {
                act[i] += row.values[k] * x[row.indices[k]];
            }
            total += violation(i, act[i]);
        }
        if (total <= 1e-6) {
            return x;
        }
        Index best = -1;
        Index jump = -1;
        Real best_delta = 0.0;
        Real best_obj = 0.0;
        Real best_val = 0.0;
        Real jump_score = -1.0;
        Real jump_val = 0.0;
        for (Index j = 0; j < p.num_cols; ++j) {
            if (p.col_type[j] == VarType::Continuous) {
                continue;
            }
            for (const Real step : {-1.0, 1.0}) {
                Real to = x[j] + step;
                if (isBinaryColumn(p, j)) {
                    to = to >= 0.5 ? 1.0 : 0.0;
                }
                to = std::clamp(to, p.col_lower[j], p.col_upper[j]);
                if (to == x[j]) {
                    continue;
                }
                const auto col = p.matrix.col(j);
                Real score = 0.0;
                Real delta = 0.0;
                for (Index k = 0; k < col.size(); ++k) {
                    const Index i = col.indices[k];
                    const Real before = violation(i, act[i]);
                    score += before > 0.0 ? weight[i] : 0.0;
                    delta +=
                        weight[i] * (violation(i, act[i] + col.values[k] * (to - x[j])) - before);
                }
                if (score > jump_score) {
                    jump_score = score;
                    jump = j;
                    jump_val = to;
                }
                const Real obj = p.obj[j] * (to - x[j]);
                if (taboo[j] <= iter && (delta < best_delta ||
                                         (delta == best_delta && delta < 0.0 && obj < best_obj))) {
                    best = j;
                    best_delta = delta;
                    best_obj = obj;
                    best_val = to;
                }
            }
        }
        if (best < 0 && jump < 0) {
            return std::nullopt;
        }
        const Index moved = best >= 0 ? best : jump;
        const Real to = best >= 0 ? best_val : jump_val;
        for (Index i = 0; i < p.num_rows; ++i) {
            const auto row = p.matrix.row(i);
            for (Index k = 0; k < row.size(); ++k) {
                act[i] += row.indices[k] == moved ? row.values[k] * (to - x[moved]) : 0.0;
            }
            weight[i] += violation(i, act[i]) > 0.0 ? 1.0 : 0.0;
        }
        x[moved] = to;
        taboo[moved] = iter + 5;
    }
    return std::nullopt;
}

TEST_CASE("FeasibilityJumpHeuristic: makes the plain version's moves", "[heuristics]") {
    std::mt19937 rng(932);
    // Whole numbers throughout, so every sum is exact in any build.
    std::uniform_int_distribution<int> coef(-4, 4);
    std::uniform_int_distribution<int> percent(0, 99);
    int found = 0;
    int found_late = 0;
    for (int round = 0; round < 300; ++round) {
        const Index n = 12;
        const Index m = 8;
        LpProblem p;
        p.num_cols = n;
        p.num_rows = m;
        std::vector<Real> planted;
        for (Index j = 0; j < n; ++j) {
            const bool binary = percent(rng) < 50;
            p.obj.push_back(coef(rng));
            p.col_lower.push_back(binary ? 0.0 : -3.0);
            p.col_upper.push_back(binary ? 1.0 : 4.0);
            p.col_type.push_back(binary              ? VarType::Binary
                                 : percent(rng) < 80 ? VarType::Integer
                                                     : VarType::Continuous);
            planted.push_back(
                std::uniform_int_distribution<int>(binary ? 0 : -3, binary ? 1 : 4)(rng));
        }
        std::vector<Triplet> entries;
        for (Index i = 0; i < m; ++i) {
            Real act = 0.0;
            for (Index j = 0; j < n; ++j) {
                const int a = coef(rng);
                if (a != 0 && percent(rng) < 40) {
                    entries.push_back({i, j, static_cast<Real>(a)});
                    act += a * planted[static_cast<std::size_t>(j)];
                }
            }
            const int kind = percent(rng);
            p.row_lower.push_back(kind < 40 ? -kInf : act);
            p.row_upper.push_back(kind < 40 || kind >= 80 ? act : kInf);
        }
        p.matrix = SparseMatrix(m, n, std::move(entries));
        const std::vector<Real> start(static_cast<std::size_t>(n), 0.0);

        DualSimplexSolver lp;
        FeasibilityJumpHeuristic fj;
        fj.setMaxRestarts(1);
        for (const Int iterations : {5, 60}) {
            CAPTURE(round, iterations);
            fj.setMaxIterations(iterations);
            const auto got = fj.run(p, lp, start, kInf);
            const auto want = plainFeasibilityJump(p, start, iterations);
            REQUIRE(got.has_value() == want.has_value());
            if (want) {
                CHECK(got->values == *want);
                ++found;
                found_late += iterations == 60 ? 1 : 0;
            }
        }
    }
    // Both short and long searches were compared, not only failures.
    CHECK(found > found_late);
    CHECK(found_late > 50);
}

// #1115: past the LP's deadline the jump makes no move, whatever its limits.
TEST_CASE("FeasibilityJumpHeuristic: a past deadline stops the moves", "[heuristics][time_limit]") {
    // x0 + x1 + x2 >= 2 on binaries: two moves from the origin.
    LpProblem problem;
    problem.num_cols = 3;
    problem.obj = {1.0, 1.0, 1.0};
    problem.col_lower.assign(3, 0.0);
    problem.col_upper.assign(3, 1.0);
    problem.col_type.assign(3, VarType::Binary);
    problem.num_rows = 1;
    problem.row_lower = {2.0};
    problem.row_upper = {kInf};
    problem.matrix = SparseMatrix(1, 3, {{0, 0, 1.0}, {0, 1, 1.0}, {0, 2, 1.0}});
    const std::vector<Real> origin(3, 0.0);

    DualSimplexSolver lp;
    FeasibilityJumpHeuristic fj;
    REQUIRE(fj.run(problem, lp, origin, kInf).has_value());
    REQUIRE(fj.lastPassCount() == 4);

    auto options = lp.getOptions();
    options.deadline = Deadline::after(0.0);
    lp.setOptions(options);
    CHECK_FALSE(fj.run(problem, lp, origin, kInf).has_value());
    CHECK(fj.lastPassCount() == 1);

    // A start that is feasible without a move is still returned.
    const std::vector<Real> feasible = {1.0, 1.0, 0.0};
    const auto kept = fj.run(problem, lp, feasible, kInf);
    REQUIRE(kept.has_value());
    CHECK(kept->values == feasible);
}

TEST_CASE("FeasibilityJumpHeuristic: respects incumbent cutoff", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    FeasibilityJumpHeuristic fj;
    auto result = fj.run(problem, lp, primals, -100.0);
    CHECK(!result.has_value());
}

// ===========================================================================
// Crossover tests
// ===========================================================================

TEST_CASE("CrossoverHeuristic: requires incumbent", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    CrossoverHeuristic xover;
    auto result = xover.run(problem, lp, primals, kInf);
    CHECK(!result.has_value());
}

TEST_CASE("CrossoverHeuristic: uses agreement-based fixing", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    CrossoverHeuristic xover;
    xover.setSubproblemIterLimit(100);
    xover.setMinFixedVars(1);

    std::vector<Real> incumbent_values = primals;
    auto result = xover.run(problem, lp, primals, 100.0, incumbent_values);
    REQUIRE(result.has_value());
    CHECK(isFeasible(problem, result->values));
}

TEST_CASE("CrossoverHeuristic: LP state restored after run", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    Real obj_before = lr.objective;
    auto primals = lp.getPrimalValues();

    CrossoverHeuristic xover;
    xover.setSubproblemIterLimit(50);
    xover.setMinFixedVars(1);
    std::vector<Real> incumbent_values = primals;
    (void)xover.run(problem, lp, primals, 100.0, incumbent_values);

    auto lr2 = lp.solve();
    REQUIRE(lr2.status == Status::Optimal);
    CHECK_THAT(lr2.objective, WithinAbs(obj_before, 1e-6));
}

// ===========================================================================
// ProximitySearch tests
// ===========================================================================

TEST_CASE("ProximitySearchHeuristic: requires incumbent", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    ProximitySearchHeuristic prox;
    auto result = prox.run(problem, lp, primals, kInf);
    CHECK(!result.has_value());
}

TEST_CASE("ProximitySearchHeuristic: finds nearby solution on knapsack", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    ProximitySearchHeuristic prox;
    prox.setSubproblemIterLimit(100);
    prox.setMinBinaryVars(1);
    std::vector<Real> incumbent_values = {1.0, 0.0, 0.0};
    auto result = prox.run(problem, lp, primals, -6.0, incumbent_values);

    if (result.has_value()) {
        CHECK(isFeasible(problem, result->values));
        CHECK(result->objective < -6.0);
    }
}

// Regression #232: the cutoff row was <= whatever the sense, and the Hamming
// distance was maximized on a maximization, so the heuristic could never
// improve a maximization's incumbent.
TEST_CASE("ProximitySearchHeuristic: improves the incumbent of a maximization", "[heuristics]") {
    // max 6x1 + 5x2 + 4x3 + z + 2, 3x1 + 2x2 + 2x3 <= 5, x binary, z in [0, 1].
    // From x = (0, 0, 1), z = 0 (objective 6), raising z improves at Hamming
    // distance 0.
    auto problem = buildKnapsack();
    problem.sense = Sense::Maximize;
    problem.obj = {6.0, 5.0, 4.0, 1.0};
    problem.obj_offset = 2.0;
    problem.num_cols = 4;
    problem.col_lower.push_back(0.0);
    problem.col_upper.push_back(1.0);
    problem.col_type.push_back(VarType::Continuous);
    problem.col_names.push_back("z");
    problem.matrix = SparseMatrix(1, 4, {{0, 0, 3.0}, {0, 1, 2.0}, {0, 2, 2.0}});

    // The MIP's LP options, as MipSolver runs its heuristics on. z is free of
    // cost in the sub-LP, so any z it allows is optimal: from the warm
    // defaults' path (#774) the sub-LP stops with the cutoff row tight,
    // z = 1e-6, an objective of 6 + 1e-6 that betterObjective's 1e-6 margin
    // does not count as better.
    DualSimplexSolver lp;
    lp.setOptions(DualSimplexOptions::legacy());
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    ProximitySearchHeuristic prox;
    prox.setSubproblemIterLimit(100);
    prox.setMinBinaryVars(1);
    // Without repair, a worse-than-incumbent LP point cannot be rounded into
    // an accidental improvement, so the improvement itself is what is tested.
    prox.setEnableRoundingRepair(false);
    const std::vector<Real> incumbent_values = {0.0, 0.0, 1.0, 0.0};
    auto result = prox.run(problem, lp, primals, 6.0, incumbent_values);

    REQUIRE(result.has_value());
    CHECK(isFeasible(problem, result->values));
    CHECK(result->objective > 6.0);
    // The binaries stay where the incumbent has them.
    CHECK(result->values[0] == 0.0);
    CHECK(result->values[1] == 0.0);
    CHECK(result->values[2] == 1.0);
}

// Regression #1080: the LP met the cutoff row by moving a binary a fraction of
// the integrality tolerance, and the unrounded point passed as an improvement
// of 1e-6 on an optimal incumbent.
TEST_CASE("ProximitySearchHeuristic: no gain within the integrality tolerance", "[heuristics]") {
    // max c x0 + (c + 1) x1, x0 + x1 <= 1.5, x binary: (0, 1) is optimal, and
    // the row's slack lets the LP raise x0 by 1e-6 / c.
    auto problem = buildKnapsack();
    problem.sense = Sense::Maximize;
    problem.num_cols = 2;
    problem.col_lower.assign(2, 0.0);
    problem.col_upper.assign(2, 1.0);
    problem.col_type.assign(2, VarType::Binary);
    problem.col_names = {"x0", "x1"};
    problem.row_upper = {1.5};
    problem.matrix = SparseMatrix(1, 2, {{0, 0, 1.0}, {0, 1, 1.0}});

    // Whether the unrounded gain passes the 1e-6 margin is rounding noise, so
    // many costs, and an offset that adds up inexactly: some pass it.
    for (Int cost = 2; cost <= 400; ++cost) {
        CAPTURE(cost);
        const Real c = static_cast<Real>(cost);
        problem.obj = {c, c + 1.0};
        problem.obj_offset = 0.1 * c;
        DualSimplexSolver lp;
        lp.setOptions(DualSimplexOptions::legacy());
        lp.load(problem);
        REQUIRE(lp.solve().status == Status::Optimal);

        ProximitySearchHeuristic prox;
        prox.setMinBinaryVars(1);
        const std::vector<Real> incumbent_values = {0.0, 1.0};
        const auto result = prox.run(problem, lp, lp.getPrimalValues(),
                                     problem.obj_offset + c + 1.0, incumbent_values);
        CHECK(prox.lastExecutedSolve());
        CHECK(!result.has_value());
    }
}

// The same where a continuous column rests on what rounding takes from the
// binary, as beside a big-M.
TEST_CASE("ProximitySearchHeuristic: no gain from a continuous column", "[heuristics]") {
    // min c x - p y, y <= m x, x binary, y in [0, u], c > p u: x = y = 0 is
    // optimal, and the LP gains m p - c for each unit of x. Rounding noise
    // again decides which costs would pass the margin.
    struct Link {
        Real m;
        Real u;
        Real price;
        Real first_cost;
        Real cost_step;
    };
    // With m = 7000 the LP's x is integral within the tolerance, and the
    // rounded point breaks the row by more than its tolerance at the lowest
    // price, by less at the others. With m = 0.1 x is not integral, and the
    // rounding repair takes it.
    const Link link =
        GENERATE(Link{7000.0, 1.0, 0.01, 1.01, 0.02}, Link{7000.0, 1.0, 2.0, 3.0, 0.02},
                 Link{7000.0, 1.0, 100.0, 101.0, 0.02}, Link{0.1, 0.05, 22.0, 1.3, 0.002});
    CAPTURE(link.m, link.price);
    LpProblem problem;
    problem.num_cols = 2;
    problem.col_lower = {0.0, 0.0};
    problem.col_upper = {1.0, link.u};
    problem.col_type = {VarType::Binary, VarType::Continuous};
    problem.col_names = {"x", "y"};
    problem.num_rows = 1;
    problem.row_lower = {-kInf};
    problem.row_upper = {0.0};
    problem.row_names = {"link"};
    problem.matrix = SparseMatrix(1, 2, {{0, 0, -link.m}, {0, 1, 1.0}});

    for (Int step = 0; step < 400; ++step) {
        CAPTURE(step);
        const Real c = link.first_cost + link.cost_step * static_cast<Real>(step);
        problem.obj = {c, -link.price};
        DualSimplexSolver lp;
        lp.setOptions(DualSimplexOptions::legacy());
        lp.load(problem);
        const auto before = lp.solve();
        REQUIRE(before.status == Status::Optimal);

        ProximitySearchHeuristic prox;
        prox.setMinBinaryVars(1);
        const std::vector<Real> incumbent_values = {0.0, 0.0};
        const auto result = prox.run(problem, lp, lp.getPrimalValues(), 0.0, incumbent_values);
        CHECK(prox.lastExecutedSolve());
        CHECK(!result.has_value());

        // The second LP's bounds are gone too.
        const auto after = lp.solve();
        REQUIRE(after.status == Status::Optimal);
        CHECK_THAT(after.objective, WithinAbs(before.objective, 1e-6));
    }
}

TEST_CASE("ProximitySearchHeuristic: LP state restored", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    Real obj_before = lr.objective;
    auto primals = lp.getPrimalValues();

    ProximitySearchHeuristic prox;
    prox.setSubproblemIterLimit(50);
    prox.setMinBinaryVars(1);
    std::vector<Real> incumbent_values = {1.0, 0.0, 0.0};
    (void)prox.run(problem, lp, primals, -6.0, incumbent_values);

    auto lr2 = lp.solve();
    REQUIRE(lr2.status == Status::Optimal);
    CHECK_THAT(lr2.objective, WithinAbs(obj_before, 1e-6));
}

// ===========================================================================
// Undercover tests
// ===========================================================================

TEST_CASE("UncoverHeuristic: finds feasible on easy MIP", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    UncoverHeuristic uc;
    uc.setSubproblemIterLimit(100);
    uc.setMinFreeVars(1);
    auto result = uc.run(problem, lp, primals, kInf);

    if (result.has_value()) {
        CHECK(isFeasible(problem, result->values));
    }
}

TEST_CASE("UncoverHeuristic: LP state restored", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    Real obj_before = lr.objective;
    auto primals = lp.getPrimalValues();

    UncoverHeuristic uc;
    uc.setSubproblemIterLimit(50);
    (void)uc.run(problem, lp, primals, kInf);

    auto lr2 = lp.solve();
    REQUIRE(lr2.status == Status::Optimal);
    CHECK_THAT(lr2.objective, WithinAbs(obj_before, 1e-6));
}

// ===========================================================================
// ZI-rounding tests
// ===========================================================================

TEST_CASE("ZiRoundingHeuristic: finds feasible on easy MIP", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    ZiRoundingHeuristic zir;
    auto result = zir.run(problem, lp, primals, kInf);

    REQUIRE(result.has_value());
    CHECK(isFeasible(problem, result->values));
}

TEST_CASE("ZiRoundingHeuristic: respects incumbent cutoff", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    ZiRoundingHeuristic zir;
    auto result = zir.run(problem, lp, primals, -100.0);
    CHECK(!result.has_value());
}

TEST_CASE("ZiRoundingHeuristic: solution is feasible when returned", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    ZiRoundingHeuristic zir;
    auto result = zir.run(problem, lp, primals, kInf);

    if (result.has_value()) {
        CHECK(isFeasible(problem, result->values));
    }
}

// ===========================================================================
// Clique rounding tests
// ===========================================================================

TEST_CASE("CliqueRoundingHeuristic: finds feasible on easy MIP", "[heuristics]") {
    auto problem = buildCliquePackingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    CliqueRoundingHeuristic clique_rounding;
    auto result = clique_rounding.run(problem, lp, primals, kInf);

    REQUIRE(result.has_value());
    CHECK(clique_rounding.lastCliqueCount() >= 1);
    CHECK(isFeasible(problem, result->values));
}

// Building the conflict graph and clique table is superlinear in the binary
// count, so the heuristic refuses models above its cap instead of stalling the
// root portfolio. Uses a set-packing row, the shape that makes the graph dense.
TEST_CASE("CliqueRoundingHeuristic: skips models above the binary cap", "[heuristics]") {
    constexpr Index n = 400;
    LpProblem problem;
    problem.name = "wide_set_packing";
    problem.sense = Sense::Minimize;
    problem.num_cols = n;
    problem.obj.assign(n, -1.0);
    problem.col_lower.assign(n, 0.0);
    problem.col_upper.assign(n, 1.0);
    problem.col_type.assign(n, VarType::Binary);
    problem.num_rows = 1;
    problem.row_lower = {-kInf};
    problem.row_upper = {1.0};
    std::vector<Triplet> trips;
    trips.reserve(n);
    for (Index j = 0; j < n; ++j) {
        trips.push_back({0, j, 1.0});
    }
    problem.matrix = SparseMatrix(1, n, std::move(trips));

    DualSimplexSolver lp;
    lp.setVerbose(false);
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    CliqueRoundingHeuristic clique_rounding;
    clique_rounding.setMaxBinaries(n - 1);
    CHECK_FALSE(clique_rounding.run(problem, lp, primals, kInf).has_value());
    CHECK(clique_rounding.lastRunSkippedTooLarge());
    CHECK(clique_rounding.lastCliqueCount() == 0);

    // Under the cap the same model is processed normally.
    clique_rounding.setMaxBinaries(n);
    clique_rounding.run(problem, lp, primals, kInf);
    CHECK_FALSE(clique_rounding.lastRunSkippedTooLarge());
    CHECK(clique_rounding.lastCliqueCount() >= 1);
}

TEST_CASE("CliqueRoundingHeuristic: solution is feasible when returned", "[heuristics]") {
    SECTION("knapsack row carries no clique structure") {
        auto problem = buildKnapsack();

        DualSimplexSolver lp;
        lp.load(problem);
        lp.solve();
        auto primals = lp.getPrimalValues();

        CliqueRoundingHeuristic clique_rounding;
        auto result = clique_rounding.run(problem, lp, primals, kInf);

        // No pair of knapsack coefficients exceeds the capacity, so there is
        // no clique to exploit and the heuristic declines.
        CHECK(clique_rounding.lastCliqueCount() == 0);
        CHECK(!result.has_value());
    }

    SECTION("overlapping cliques stay consistent") {
        auto problem = buildOverlappingCliqueMip();

        DualSimplexSolver lp;
        lp.load(problem);
        lp.solve();

        // x1 wins the first clique, which must then drive x4 out of the
        // second one even though its LP value is high.
        std::vector<Real> primals = {0.6, 0.4, 0.0, 0.7};

        CliqueRoundingHeuristic clique_rounding;
        auto result = clique_rounding.run(problem, lp, primals, kInf);

        REQUIRE(result.has_value());
        CHECK(clique_rounding.lastCliqueCount() >= 2);
        CHECK(isFeasible(problem, result->values));
        CHECK(result->values[0] + result->values[3] <= 1.0 + 1e-6);
    }
}

TEST_CASE("CliqueRoundingHeuristic: respects incumbent cutoff", "[heuristics]") {
    auto problem = buildCliquePackingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    CliqueRoundingHeuristic clique_rounding;
    auto result = clique_rounding.run(problem, lp, primals, -100.0);
    CHECK(!result.has_value());
}

TEST_CASE("CliqueRoundingHeuristic: never rounds two clique members to 1", "[heuristics]") {
    auto problem = buildCliquePackingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();

    // Hand-built fractional point: rounding x1 and x2 to nearest would put two
    // members of the packing clique at 1.
    std::vector<Real> primals = {0.5, 0.5, 0.0, 0.9};

    CliqueRoundingHeuristic clique_rounding;
    auto result = clique_rounding.run(problem, lp, primals, kInf);

    REQUIRE(result.has_value());
    CHECK(clique_rounding.lastCliqueCount() >= 1);
    CHECK(isFeasible(problem, result->values));

    Int ones = 0;
    for (Index j = 0; j < 3; ++j) {
        if (result->values[j] > 0.5)
            ++ones;
    }
    CHECK(ones <= 1);
}

// ===========================================================================
// Shifting tests
// ===========================================================================

TEST_CASE("ShiftingHeuristic: finds feasible on easy MIP", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    ShiftingHeuristic shift;
    auto result = shift.run(problem, lp, primals, kInf);

    REQUIRE(result.has_value());
    CHECK(isFeasible(problem, result->values));
}

TEST_CASE("ShiftingHeuristic: solution is feasible when returned", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    ShiftingHeuristic shift;
    auto result = shift.run(problem, lp, primals, kInf);

    if (result.has_value()) {
        CHECK(isFeasible(problem, result->values));
    }
}

// ===========================================================================
// RandomizedRounding tests
// ===========================================================================

TEST_CASE("RandomizedRoundingHeuristic: finds feasible on easy MIP", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    RandomizedRoundingHeuristic rr;
    rr.setNumTrials(20);
    auto result = rr.run(problem, lp, primals, kInf);

    REQUIRE(result.has_value());
    CHECK(isFeasible(problem, result->values));
}

TEST_CASE("RandomizedRoundingHeuristic: solution is feasible when returned", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    RandomizedRoundingHeuristic rr;
    rr.setNumTrials(30);
    auto result = rr.run(problem, lp, primals, kInf);

    if (result.has_value()) {
        CHECK(isFeasible(problem, result->values));
    }
}

TEST_CASE("RandomizedRoundingHeuristic: respects incumbent cutoff", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    RandomizedRoundingHeuristic rr;
    auto result = rr.run(problem, lp, primals, -100.0);
    CHECK(!result.has_value());
}

// ===========================================================================
// ReducedCost tests
// ===========================================================================

TEST_CASE("ReducedCostHeuristic: finds feasible on easy MIP", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    ReducedCostHeuristic rc;
    rc.setSubproblemIterLimit(100);
    rc.setRcThreshold(0.01);
    rc.setMinFixedVars(1);
    auto result = rc.run(problem, lp, primals, kInf);

    if (result.has_value()) {
        CHECK(isFeasible(problem, result->values));
    }
}

TEST_CASE("ReducedCostHeuristic: LP state restored", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    Real obj_before = lr.objective;
    auto primals = lp.getPrimalValues();

    ReducedCostHeuristic rc;
    rc.setSubproblemIterLimit(50);
    rc.setRcThreshold(0.01);
    rc.setMinFixedVars(1);
    (void)rc.run(problem, lp, primals, kInf);

    auto lr2 = lp.solve();
    REQUIRE(lr2.status == Status::Optimal);
    CHECK_THAT(lr2.objective, WithinAbs(obj_before, 1e-6));
}

// ===========================================================================
// PropagationCompletion tests
// ===========================================================================

TEST_CASE("PropagationCompletionHeuristic: finds feasible on easy MIP", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    PropagationCompletionHeuristic pc;
    auto result = pc.run(problem, lp, primals, kInf);

    REQUIRE(result.has_value());
    CHECK(isFeasible(problem, result->values));
}

TEST_CASE("PropagationCompletionHeuristic: solution is feasible when returned", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    PropagationCompletionHeuristic pc;
    auto result = pc.run(problem, lp, primals, kInf);

    if (result.has_value()) {
        CHECK(isFeasible(problem, result->values));
    }
}

// ===========================================================================
// OneOpt tests
// ===========================================================================

TEST_CASE("OneOptHeuristic: improves incumbent on knapsack", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    OneOptHeuristic oneopt;
    // Start from a suboptimal feasible solution: x1=1, x2=0, x3=0 with obj=-6.
    std::vector<Real> incumbent_values = {1.0, 0.0, 0.0};
    auto result = oneopt.run(problem, incumbent_values, -6.0);

    if (result.has_value()) {
        CHECK(isFeasible(problem, result->values));
        CHECK(result->objective < -6.0);
    }
}

TEST_CASE("OneOptHeuristic: requires incumbent", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    OneOptHeuristic oneopt;
    auto result = oneopt.run(problem, lp, primals, kInf);
    CHECK(!result.has_value());
}

// ===========================================================================
// TwoOpt tests
// ===========================================================================

TEST_CASE("TwoOptHeuristic: improves incumbent on knapsack", "[heuristics]") {
    auto problem = buildKnapsack();

    TwoOptHeuristic twoopt;
    // Start from x1=0, x2=0, x3=1 with obj=-4.
    std::vector<Real> incumbent_values = {0.0, 0.0, 1.0};
    auto result = twoopt.run(problem, incumbent_values, -4.0);

    if (result.has_value()) {
        CHECK(isFeasible(problem, result->values));
        CHECK(result->objective < -4.0);
    }
}

TEST_CASE("TwoOptHeuristic: requires incumbent", "[heuristics]") {
    auto problem = buildEasyRoundingMip();

    DualSimplexSolver lp;
    lp.load(problem);
    lp.solve();
    auto primals = lp.getPrimalValues();

    TwoOptHeuristic twoopt;
    auto result = twoopt.run(problem, lp, primals, kInf);
    CHECK(!result.has_value());
}

// ===========================================================================
// Root portfolio wiring
// ===========================================================================

TEST_CASE("HeuristicRuntime: time limit stops a root heuristic LP", "[heuristics][time_limit]") {
    struct ExpireOnHeuristicSolve final : DualSimplexSolver {
        std::atomic<bool> expired{false};
        std::vector<Status> statuses;

        LpResult solve() override {
            // Expire after admission to the heuristic. The stop flag tells the
            // portfolio's copy of the deadline, and the zero time left tells
            // the simplex solve, without waiting for a wall-clock interval.
            expired.store(true, std::memory_order_relaxed);
            auto options = getOptions();
            options.deadline = Deadline::after(0.0);
            setOptions(options);
            auto result = DualSimplexSolver::solve();
            statuses.push_back(result.status);
            return result;
        }
    } lp;

    const auto problem = buildFractionalSingleIntMip();
    lp.load(problem);
    REQUIRE(lp.DualSimplexSolver::solve().status == Status::Optimal);
    const auto primals = lp.getPrimalValues();
    // Rounding 4.6 up violates the row, leaving the auxiliary LP eligible.
    REQUIRE_THAT(primals[0], WithinAbs(4.6, 1e-6));
    auto options = lp.getOptions();
    options.deadline = Deadline{}.orStop(&lp.expired);
    lp.setOptions(options);

    HeuristicRuntimeConfig config;
    config.mode = HeuristicRuntimeMode::Opportunistic;
    HeuristicRuntime runtime(config);
    const RootHeuristicContext ctx{
        .problem = problem,
        .lp = lp,
        .primals = primals,
        .root_int_inf = 1,
        .root_int_vars = 1,
    };
    Real incumbent = kInf;
    std::vector<Real> best_solution;
    const auto out = runtime.runRootPortfolio(ctx, incumbent, best_solution);

    CHECK(out.rounding_improvements == 0);
    CHECK(out.auxobj_calls == 1);
    REQUIRE(lp.statuses.size() == 1);
    CHECK(lp.statuses.front() == Status::TimeLimit);
    CHECK(out.auxobj_improvements == 0);
    CHECK(out.zeroobj_calls == 0);
}

// min 10y + 1.5w  s.t.  x - 10y <= 0,  x + w >= 3,  x <= 10, y binary, w <= 2.
// The LP optimum has y fractional. No row blocks raising y, so LP rounding
// fixes y = 1, and the LP then moves the continuous x off its LP value to
// save w: rounding y alone cannot get that objective.
static LpProblem buildFixedChargeMip() {
    LpProblem lp;
    lp.name = "fixed_charge";
    lp.sense = Sense::Minimize;
    lp.num_cols = 3;
    lp.obj = {0.0, 10.0, 1.5};
    lp.col_lower = {0.0, 0.0, 0.0};
    lp.col_upper = {10.0, 1.0, 2.0};
    lp.col_type = {VarType::Continuous, VarType::Binary, VarType::Continuous};
    lp.col_names = {"x", "y", "w"};
    lp.num_rows = 2;
    lp.row_lower = {-kInf, 3.0};
    lp.row_upper = {0.0, kInf};
    lp.row_names = {"open", "demand"};
    std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 1, -10.0}, {1, 0, 1.0}, {1, 2, 1.0}};
    lp.matrix = SparseMatrix(2, 3, std::move(trips));
    return lp;
}

TEST_CASE("LpRoundingHeuristic: the LP places the continuous columns", "[heuristics]") {
    const auto problem = buildFixedChargeMip();
    DualSimplexSolver lp;
    lp.load(problem);
    const auto root = lp.solve();
    REQUIRE(root.status == Status::Optimal);

    // A point with w at its bound: no rounding of y alone reaches w = 0.
    const std::vector<Real> point = {1.0, 0.1, 2.0};
    lp.setIterationLimit(4321);
    LpRoundingHeuristic rounding;
    const auto found = rounding.run(problem, lp, point, kInf);

    REQUIRE(found.has_value());
    CHECK(isFeasible(problem, found->values));
    CHECK(found->values[1] == 1.0);
    CHECK_THAT(found->objective, WithinAbs(10.0, 1e-9));
    CHECK(rounding.lastExecutedSolve());

    // The limit, bounds and basis are back: the LP is optimal where it stood.
    CHECK(lp.getIterationLimit() == 4321);
    for (Index j = 0; j < problem.num_cols; ++j) {
        Real lower = -1.0;
        Real upper = -1.0;
        lp.getColBounds(j, lower, upper);
        CHECK(lower == problem.col_lower[j]);
        CHECK(upper == problem.col_upper[j]);
    }
    const auto again = lp.solve();
    CHECK(again.status == Status::Optimal);
    CHECK(again.iterations == 0);
    CHECK_THAT(again.objective, WithinAbs(root.objective, 1e-9));

    // Nothing to return that does not beat the incumbent.
    CHECK_FALSE(rounding.run(problem, lp, point, 10.0).has_value());
}

TEST_CASE("LpRoundingHeuristic: the LP gets no padded continuous bounds", "[heuristics]") {
    // Maximize 10t + c with t <= 4a, t + 12a <= 12 and t + c <= 3: a = 0 gives
    // t = 0 and c = 3. A bound propagated from t <= 4a allows t the row
    // tolerance, worth 9 times that in the objective.
    LpProblem problem;
    problem.sense = Sense::Maximize;
    problem.num_cols = 3;
    problem.obj = {0.0, 10.0, 1.0};
    problem.col_lower = {0.0, 0.0, 0.0};
    problem.col_upper = {1.0, 3.0, 3.0};
    problem.col_type = {VarType::Binary, VarType::Continuous, VarType::Continuous};
    problem.col_names = {"a", "t", "c"};
    problem.num_rows = 3;
    problem.row_lower = {-kInf, -kInf, -kInf};
    problem.row_upper = {0.0, 12.0, 3.0};
    problem.row_names = {"link", "cap", "share"};
    problem.matrix = SparseMatrix(
        3, 3, {{0, 1, 1.0}, {0, 0, -4.0}, {1, 1, 1.0}, {1, 0, 12.0}, {2, 1, 1.0}, {2, 2, 1.0}});
    DualSimplexSolver lp;
    lp.load(problem);
    REQUIRE(lp.solve().status == Status::Optimal);

    LpRoundingHeuristic rounding;
    const auto found = rounding.run(problem, lp, std::vector<Real>{0.0, 0.0, 3.0}, -kInf);
    REQUIRE(found.has_value());
    CHECK_THAT(found->objective, WithinAbs(3.0, 1e-9));
}

TEST_CASE("LpRoundingHeuristic: a pure integer model needs no LP", "[heuristics]") {
    const auto problem = buildKnapsack();
    DualSimplexSolver lp;
    lp.load(problem);
    REQUIRE(lp.solve().status == Status::Optimal);

    LpRoundingHeuristic rounding;
    const auto found = rounding.run(problem, lp, lp.getPrimalValues(), kInf);

    REQUIRE(found.has_value());
    CHECK(isFeasible(problem, found->values));
    CHECK_FALSE(rounding.lastExecutedSolve());
    CHECK(rounding.lastLpIterations() == 0);
}

TEST_CASE("LpRoundingHeuristic: a failed propagation leaves the LP alone", "[heuristics]") {
    // 2x + 2y = 3 has no integer point, which propagation finds.
    LpProblem problem;
    problem.num_cols = 2;
    problem.obj = {1.0, 1.0};
    problem.col_lower = {0.0, 0.0};
    problem.col_upper = {1.0, 1.0};
    problem.col_type = {VarType::Binary, VarType::Binary};
    problem.col_names = {"x", "y"};
    problem.num_rows = 1;
    problem.row_lower = {3.0};
    problem.row_upper = {3.0};
    problem.row_names = {"odd"};
    problem.matrix = SparseMatrix(1, 2, {{0, 0, 2.0}, {0, 1, 2.0}});
    DualSimplexSolver lp;
    lp.load(problem);
    REQUIRE(lp.solve().status == Status::Optimal);

    LpRoundingHeuristic rounding;
    CHECK_FALSE(rounding.run(problem, lp, lp.getPrimalValues(), kInf).has_value());
    CHECK_FALSE(rounding.lastExecutedSolve());
}

// min x  s.t.  x - 4y <= 0,  x + y >= 2,  x + 6y <= 9,  x <= 3, y binary: rows
// block y both ways, and only y = 1 has a point, the best at x = 1.
static LpProblem buildBothWaysLockedMip() {
    LpProblem problem;
    problem.num_cols = 2;
    problem.obj = {1.0, 0.0};
    problem.col_lower = {0.0, 0.0};
    problem.col_upper = {3.0, 1.0};
    problem.col_type = {VarType::Continuous, VarType::Binary};
    problem.col_names = {"x", "y"};
    problem.num_rows = 3;
    problem.row_lower = {-kInf, 2.0, -kInf};
    problem.row_upper = {0.0, kInf, 9.0};
    problem.row_names = {"open", "demand", "cap"};
    problem.matrix = SparseMatrix(
        3, 2, {{0, 0, 1.0}, {0, 1, -4.0}, {1, 0, 1.0}, {1, 1, 1.0}, {2, 0, 1.0}, {2, 1, 6.0}});
    return problem;
}

TEST_CASE("Central rounding: the centre is feasible and off the bounds", "[heuristics]") {
    // x + y + z = 1 in the unit box, with a cost that the centre ignores.
    LpProblem problem;
    problem.num_cols = 3;
    problem.obj = {100.0, 0.0, -100.0};
    problem.col_lower = {0.0, 0.0, 0.0};
    problem.col_upper = {1.0, 1.0, 1.0};
    problem.col_type = {VarType::Binary, VarType::Binary, VarType::Binary};
    problem.col_names = {"x", "y", "z"};
    problem.num_rows = 1;
    problem.row_lower = {1.0};
    problem.row_upper = {1.0};
    problem.row_names = {"one"};
    problem.matrix = SparseMatrix(1, 3, {{0, 0, 1.0}, {0, 1, 1.0}, {0, 2, 1.0}});
    const auto centre = heuristic_detail::computeCentralPoint(problem, 10.0);
    REQUIRE(centre.values.size() == 3);
    for (const Real v : centre.values) {
        CHECK_THAT(v, WithinAbs(1.0 / 3.0, 1e-3));
    }
    // In the unit of the cut loop's budget, which the barrier's operations used up (#1024).
    CHECK(centre.work_units > 0.0);
    CHECK(centre.work_units < 0.01);

    // Past its work, none either, whatever the time left.
    CHECK(heuristic_detail::computeCentralPoint(problem, 10.0, 1.0).values.empty());

    // No point, no centre.
    problem.row_lower = {4.0};
    problem.row_upper = {4.0};
    CHECK(heuristic_detail::computeCentralPoint(problem, 10.0).values.empty());
}

TEST_CASE("Central rounding: the line to the centre reaches a feasible rounding", "[heuristics]") {
    const auto problem = buildBothWaysLockedMip();
    const std::vector<Real> vertex = {1.6, 0.4};
    const std::vector<Real> centre = {2.0, 0.8};
    // y rounds to 0 at the vertex, which has no point, then to 1.
    const auto line = heuristic_detail::runCentralRounding(problem, vertex, centre, kInf, {});
    CHECK(line.points == 2);
    REQUIRE(line.solution.has_value());
    CHECK(isFeasible(problem, line.solution->values));
    CHECK(line.solution->values[1] == 1.0);
    CHECK_THAT(line.solution->objective, WithinAbs(1.0, 1e-9));

    const auto alone = heuristic_detail::runCentralRounding(problem, {}, centre, kInf, {});
    CHECK(alone.points == 1);
    REQUIRE(alone.solution.has_value());
    CHECK_THAT(alone.solution->objective, WithinAbs(1.0, 1e-9));

    // Nothing that does not beat the incumbent, and nothing past the deadline.
    CHECK_FALSE(heuristic_detail::runCentralRounding(problem, vertex, centre, 1.0, {}).solution);
    const auto late =
        heuristic_detail::runCentralRounding(problem, vertex, centre, kInf, Deadline::after(0.0));
    CHECK(late.points == 0);
    CHECK_FALSE(late.solution);
}

TEST_CASE("Central rounding: a pure integer model needs no LP", "[heuristics]") {
    const auto problem = buildKnapsack();
    const std::vector<Real> centre = {0.2, 0.2, 0.2};
    const auto found = heuristic_detail::runCentralRounding(problem, {}, centre, kInf, {});
    REQUIRE(found.solution.has_value());
    CHECK(isFeasible(problem, found.solution->values));
    CHECK(found.lp_iterations == 0);
}

TEST_CASE("LpRoundingHeuristic: the seed draws the thresholds", "[heuristics]") {
    // 1 <= sum x <= 9 over 10 binaries at 0.5: locked both ways, so each is
    // rounded at its own random threshold, and nearly every point is feasible.
    constexpr Index kCols = 10;
    LpProblem problem;
    problem.num_cols = kCols;
    problem.obj.assign(kCols, 1.0);
    problem.col_lower.assign(kCols, 0.0);
    problem.col_upper.assign(kCols, 1.0);
    problem.col_type.assign(kCols, VarType::Binary);
    problem.num_rows = 1;
    problem.row_lower = {1.0};
    problem.row_upper = {9.0};
    problem.row_names = {"range"};
    std::vector<Triplet> trips;
    for (Index j = 0; j < kCols; ++j) {
        problem.col_names.push_back("x" + std::to_string(j));
        trips.push_back({0, j, 1.0});
    }
    problem.matrix = SparseMatrix(1, kCols, std::move(trips));
    DualSimplexSolver lp;
    lp.load(problem);
    const std::vector<Real> point(kCols, 0.5);

    const auto round = [&](uint64_t seed) {
        LpRoundingHeuristic rounding;
        rounding.setSeed(seed);
        const auto found = rounding.run(problem, lp, point, kInf);
        REQUIRE(found.has_value());
        CHECK(isFeasible(problem, found->values));
        return found->values;
    };
    const auto first = round(1);
    CHECK(round(1) == first);
    // The columns have thresholds of their own, on both sides of 0.5.
    CHECK(std::ranges::count(first, 0.0) > 0);
    CHECK(std::ranges::count(first, 1.0) > 0);
    CHECK((round(2) != first || round(3) != first));
}

TEST_CASE("LpRoundingHeuristic: the most locked column is fixed first", "[heuristics]") {
    // a + b = 1, both at 1: the one fixed first stays there and propagation
    // puts the other at 0. The slack row on b gives it more locks than a.
    LpProblem problem;
    problem.num_cols = 2;
    problem.obj = {1.0, 1.0};
    problem.col_lower = {0.0, 0.0};
    problem.col_upper = {1.0, 1.0};
    problem.col_type = {VarType::Binary, VarType::Binary};
    problem.col_names = {"a", "b"};
    problem.num_rows = 2;
    problem.row_lower = {1.0, -5.0};
    problem.row_upper = {1.0, 5.0};
    problem.row_names = {"one", "slack"};
    problem.matrix = SparseMatrix(2, 2, {{0, 0, 1.0}, {0, 1, 1.0}, {1, 1, 1.0}});
    DualSimplexSolver lp;
    lp.load(problem);

    LpRoundingHeuristic rounding;
    const auto found = rounding.run(problem, lp, std::vector<Real>{1.0, 1.0}, kInf);
    REQUIRE(found.has_value());
    CHECK(found->values == std::vector<Real>{0.0, 1.0});
}

TEST_CASE("LpRoundingHeuristic: the fixings share one propagation budget", "[heuristics]") {
    // 20 binaries in one row, each rounded down to 0: each fixing wakes the
    // row. One pass's worth is one visit, not one per fixing.
    constexpr Index kCols = 20;
    LpProblem problem;
    problem.num_cols = kCols;
    problem.obj.assign(kCols, -1.0);
    problem.col_lower.assign(kCols, 0.0);
    problem.col_upper.assign(kCols, 1.0);
    problem.col_type.assign(kCols, VarType::Binary);
    problem.num_rows = 1;
    problem.row_lower = {-kInf};
    problem.row_upper = {10.0};
    problem.row_names = {"cap"};
    std::vector<Triplet> trips;
    for (Index j = 0; j < kCols; ++j) {
        problem.col_names.push_back("x" + std::to_string(j));
        trips.push_back({0, j, 1.0});
    }
    problem.matrix = SparseMatrix(1, kCols, std::move(trips));
    DualSimplexSolver lp;
    lp.load(problem);
    const std::vector<Real> point(kCols, 0.0);

    LpRoundingHeuristic rounding;
    CHECK(rounding.run(problem, lp, point, kInf).has_value());
    CHECK(rounding.lastRowVisits() == kCols);

    // With the budget spent the other columns are still rounded.
    rounding.setPropagationRounds(1);
    CHECK(rounding.run(problem, lp, point, kInf).has_value());
    CHECK(rounding.lastRowVisits() == 1);

    // Past the LP's deadline there is nothing to find.
    auto options = lp.getOptions();
    options.deadline = Deadline::after(0.0);
    lp.setOptions(options);
    CHECK_FALSE(rounding.run(problem, lp, point, kInf).has_value());
    CHECK(rounding.lastRowVisits() == 0);
    CHECK_FALSE(rounding.lastExecutedSolve());
}

// Pins the wiring of runRootPortfolio: every heuristic in the root portfolio
// must actually be invoked. Without this the per-heuristic call counters are
// asserted nowhere and a heuristic could silently drop out of the portfolio.
TEST_CASE("HeuristicRuntime: root portfolio invokes every heuristic", "[heuristics]") {
    auto problem = buildKnapsack();

    DualSimplexSolver lp;
    lp.load(problem);
    auto lr = lp.solve();
    REQUIRE(lr.status == Status::Optimal);
    auto primals = lp.getPrimalValues();

    Int root_int_inf = 0;
    Int root_int_vars = 0;
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (problem.col_type[j] == VarType::Continuous)
            continue;
        ++root_int_vars;
        if (!isIntegral(primals[j], 1e-6))
            ++root_int_inf;
    }
    REQUIRE(root_int_inf > 0);

    HeuristicRuntimeConfig config;
    HeuristicRuntime runtime(config);

    // A large reported total work budget keeps the deterministic budget
    // manager from gating the later portfolio entries; the point of this test
    // is the wiring, not the budget policy (which budget tests cover).
    RootHeuristicContext ctx{
        .problem = problem,
        .lp = lp,
        .primals = primals,
        .root_int_inf = root_int_inf,
        .root_int_vars = root_int_vars,
        .node_count = 0,
        .thread_id = 0,
        .total_work_units = 1.0e6,
        .solution_pool = nullptr,
    };

    SECTION("heuristics that need no incumbent all run") {
        Real incumbent = kInf;
        std::vector<Real> best_solution;
        const auto out = runtime.runRootPortfolio(ctx, incumbent, best_solution);

        CHECK(out.zirounding_calls >= 1);
        CHECK(out.shifting_calls >= 1);
        CHECK(out.randrounding_calls >= 1);
        CHECK(out.propcompletion_calls >= 1);
        CHECK(out.cliquerounding_calls >= 1);
        CHECK(out.lprounding_calls == 1);
        CHECK(out.feasjump_calls >= 1);
        CHECK(out.undercover_calls >= 1);
        CHECK(out.reducedcost_calls >= 1);

        if (incumbent < kInf) {
            REQUIRE(!best_solution.empty());
            CHECK(isFeasible(problem, best_solution));
        }
    }

    SECTION("the rounding heuristics also start from the point before the cuts") {
        const std::vector<Real> pre_cut = {1.0, 0.5, 0.5};
        auto two_points = ctx;
        two_points.pre_cut_primals = pre_cut;
        Real incumbent = kInf;
        std::vector<Real> best_solution;
        const auto both = runtime.runRootPortfolio(two_points, incumbent, best_solution);
        CHECK(both.zirounding_calls == 2);
        CHECK(both.propcompletion_calls == 2);
        CHECK(both.lprounding_calls == 2);

        // Cuts that did not move the point give no second one.
        auto same_point = ctx;
        same_point.pre_cut_primals = primals;
        incumbent = kInf;
        best_solution.clear();
        const auto once = runtime.runRootPortfolio(same_point, incumbent, best_solution);
        CHECK(once.zirounding_calls == 1);
        CHECK(once.lprounding_calls == 1);
    }

    SECTION("a zero iteration limit skips LP rounding") {
        config.root_lp_rounding_iter_limit = 0;
        HeuristicRuntime without(config);
        Real incumbent = kInf;
        std::vector<Real> best_solution;
        const auto out = without.runRootPortfolio(ctx, incumbent, best_solution);
        CHECK(out.lprounding_calls == 0);
        CHECK(out.propcompletion_calls == 1);
    }

    SECTION("incumbent-driven heuristics run once a solution is seeded") {
        // Suboptimal but feasible knapsack point: 3*1 <= 5, obj = -6.
        std::vector<Real> best_solution = {1.0, 0.0, 0.0};
        REQUIRE(isFeasible(problem, best_solution));
        Real incumbent = -6.0;

        const auto out = runtime.runRootPortfolio(ctx, incumbent, best_solution);

        CHECK(out.crossover_calls >= 1);
        CHECK(out.proximity_calls >= 1);
        CHECK(out.oneopt_calls >= 1);
        CHECK(out.twoopt_calls >= 1);

        REQUIRE(incumbent < kInf);
        REQUIRE(!best_solution.empty());
        CHECK(isFeasible(problem, best_solution));
    }

    SECTION("past the root LP's deadline no budgeted heuristic runs") {
        // #355: the deadline the MIP solver arms on the root LP also ends
        // the portfolio's budgeted calls, the LP heuristics and feasibility
        // jump; only the cheap LP-free roundings still run.
        auto opts = lp.getOptions();
        opts.deadline = Deadline::after(0.0);
        lp.setOptions(opts);

        // Without an incumbent: the heuristics that look for a first one.
        Real no_incumbent = kInf;
        std::vector<Real> no_solution;
        const auto first = runtime.runRootPortfolio(ctx, no_incumbent, no_solution);
        CHECK(first.auxobj_calls == 0);
        CHECK(first.zeroobj_calls == 0);
        CHECK(first.feaspump_calls == 0);
        CHECK(first.rens_calls == 0);
        CHECK(first.lprounding_calls == 0);
        CHECK(first.feasjump_calls == 0);
        CHECK(first.lp_iterations == 0);

        // With one: the heuristics that improve it.
        std::vector<Real> best_solution = {1.0, 0.0, 0.0};
        Real incumbent = -6.0;

        const auto out = runtime.runRootPortfolio(ctx, incumbent, best_solution);

        CHECK(out.rins_calls == 0);
        CHECK(out.localbranching_calls == 0);
        CHECK(out.feasjump_calls == 0);
        CHECK(out.undercover_calls == 0);
        CHECK(out.reducedcost_calls == 0);
        CHECK(out.crossover_calls == 0);
        CHECK(out.proximity_calls == 0);
        CHECK(out.oneopt_calls == 0);
        CHECK(out.twoopt_calls == 0);
        CHECK(out.lp_iterations == 0);
        CHECK(out.zirounding_calls >= 1);
    }
}

// ---------------------------------------------------------------------------
// Concurrent root heuristics (#793).
// ---------------------------------------------------------------------------

namespace {

/// A 3-row multi-dimensional knapsack on 24 binaries, coefficients from a
/// fixed LCG, so its root LP point leaves a few fractional columns.
LpProblem buildMultiKnapsack() {
    constexpr Index kCols = 24;
    constexpr Index kRows = 3;
    LpProblem lp;
    lp.name = "multiknapsack";
    lp.sense = Sense::Minimize;
    lp.num_cols = kCols;
    lp.col_lower.assign(kCols, 0.0);
    lp.col_upper.assign(kCols, 1.0);
    lp.col_type.assign(kCols, VarType::Binary);
    uint64_t state = 12345;
    auto draw = [&state](Int lo, Int hi) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<Real>(lo + static_cast<Int>((state >> 33U) % (hi - lo + 1)));
    };
    std::vector<Triplet> trips;
    for (Index j = 0; j < kCols; ++j) {
        lp.obj.push_back(-draw(10, 40));
        lp.col_names.push_back("x" + std::to_string(j));
    }
    for (Index i = 0; i < kRows; ++i) {
        Real total = 0.0;
        for (Index j = 0; j < kCols; ++j) {
            const Real a = draw(5, 30);
            total += a;
            trips.push_back({i, j, a});
        }
        lp.row_lower.push_back(-kInf);
        lp.row_upper.push_back(std::floor(total / 3.0));
        lp.row_names.push_back("cap" + std::to_string(i));
    }
    lp.num_rows = kRows;
    lp.matrix = SparseMatrix(kRows, kCols, std::move(trips));
    return lp;
}

struct RootRun {
    Real incumbent = kInf;
    std::vector<Real> solution;
    RootHeuristicOutcome out;
};

/// The root portfolio on `problem`'s root LP at `threads` concurrent threads
/// (0: in sequence), from `incumbent` and `solution`; `expired` arms a
/// deadline already past on the root LP.
RootRun runRoot(const LpProblem& problem, Int threads, Real incumbent = kInf,
                std::vector<Real> solution = {}, bool expired = false) {
    DualSimplexSolver lp;
    lp.load(problem);
    REQUIRE(lp.solve().status == Status::Optimal);
    const auto primals = lp.getPrimalValues();
    Int root_int_inf = 0;
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (!isIntegral(primals[j], 1e-6)) {
            ++root_int_inf;
        }
    }
    REQUIRE(root_int_inf > 0);
    if (expired) {
        auto opts = lp.getOptions();
        opts.deadline = Deadline::after(0.0);
        lp.setOptions(opts);
    }

    HeuristicRuntimeConfig config;
    config.root_concurrent_threads = threads;
    HeuristicRuntime runtime(config);
    // A large work total keeps the budget from gating the portfolio, as in
    // the wiring test above.
    const RootHeuristicContext ctx{
        .problem = problem,
        .lp = lp,
        .primals = primals,
        .root_int_inf = root_int_inf,
        .root_int_vars = problem.num_cols,
        .node_count = 0,
        .thread_id = 0,
        .total_work_units = 1.0e6,
        .solution_pool = nullptr,
    };
    RootRun run{incumbent, std::move(solution), {}};
    run.out = runtime.runRootPortfolio(ctx, run.incumbent, run.solution);
    // The phases ran on copies: the root LP keeps its own optimal point.
    if (threads > 1) {
        CHECK_FALSE(run.out.basis_dirty);
        CHECK(lp.getPrimalValues() == primals);
    }
    return run;
}

}  // namespace

TEST_CASE("HeuristicRuntime: concurrent root heuristics do as well as the sequential run",
          "[heuristics][runtime]") {
    for (const auto& problem : {buildKnapsack(), buildMultiKnapsack()}) {
        INFO(problem.name);
        const auto sequential = runRoot(problem, 0);
        const auto concurrent = runRoot(problem, 4);
        REQUIRE(sequential.incumbent < kInf);
        REQUIRE(concurrent.incumbent < kInf);
        CHECK(concurrent.incumbent <= sequential.incumbent + 1e-9);
        CHECK(isFeasible(problem, concurrent.solution));
        Real objective = 0.0;
        for (Index j = 0; j < problem.num_cols; ++j) {
            objective += problem.obj[j] * concurrent.solution[j];
        }
        CHECK_THAT(objective, WithinAbs(concurrent.incumbent, 1e-6));
    }
}

TEST_CASE("HeuristicRuntime: concurrent root heuristics repeat exactly", "[heuristics][runtime]") {
    const auto problem = buildMultiKnapsack();
    const auto first = runRoot(problem, 4);
    for (Int repeat = 0; repeat < 4; ++repeat) {
        const auto again = runRoot(problem, 4);
        CHECK(again.incumbent == first.incumbent);
        CHECK(again.solution == first.solution);
        CHECK(again.out.calls == first.out.calls);
        CHECK(again.out.improvements == first.out.improvements);
        CHECK(again.out.lp_iterations == first.out.lp_iterations);
        CHECK(again.out.work_units == first.out.work_units);
        CHECK(again.out.rins_improvements == first.out.rins_improvements);
        CHECK(again.out.localbranching_improvements == first.out.localbranching_improvements);
    }
}

TEST_CASE("HeuristicRuntime: concurrent root portfolio invokes every heuristic",
          "[heuristics][runtime]") {
    const auto problem = buildKnapsack();

    SECTION("without an incumbent") {
        const auto run = runRoot(problem, 4);
        CHECK(run.out.zirounding_calls == 1);
        CHECK(run.out.shifting_calls == 1);
        CHECK(run.out.randrounding_calls == 1);
        CHECK(run.out.propcompletion_calls == 1);
        CHECK(run.out.cliquerounding_calls == 1);
        CHECK(run.out.lprounding_calls == 1);
        CHECK(run.out.feasjump_calls == 1);
        CHECK(run.out.undercover_calls == 1);
        CHECK(run.out.reducedcost_calls == 1);
    }

    SECTION("from a seeded incumbent, the neighbourhoods side by side") {
        const auto run = runRoot(problem, 4, -6.0, {1.0, 0.0, 0.0});
        CHECK(run.out.rins_calls == 1);
        CHECK(run.out.localbranching_calls == 3);
        CHECK(run.out.crossover_calls == 1);
        CHECK(run.out.proximity_calls == 1);
        CHECK(run.out.oneopt_calls == 1);
        CHECK(run.out.twoopt_calls == 1);
        REQUIRE(run.incumbent <= -6.0);
        CHECK(isFeasible(problem, run.solution));
    }

    SECTION("past the root LP's deadline no budgeted heuristic runs") {
        const auto first = runRoot(problem, 4, kInf, {}, true);
        CHECK(first.out.auxobj_calls == 0);
        CHECK(first.out.rens_calls == 0);
        CHECK(first.out.lprounding_calls == 0);
        CHECK(first.out.feasjump_calls == 0);
        CHECK(first.out.lp_iterations == 0);
        CHECK(first.out.zirounding_calls == 1);

        const auto out = runRoot(problem, 4, -6.0, {1.0, 0.0, 0.0}, true).out;
        CHECK(out.rins_calls == 0);
        CHECK(out.localbranching_calls == 0);
        CHECK(out.crossover_calls == 0);
        CHECK(out.proximity_calls == 0);
        CHECK(out.undercover_calls == 0);
        CHECK(out.oneopt_calls == 0);
        CHECK(out.twoopt_calls == 0);
        CHECK(out.lp_iterations == 0);
    }
}
