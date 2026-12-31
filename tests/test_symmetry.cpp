#include "mipx/lp_problem.h"
#include "mipx/sparse_matrix.h"
#include "mipx/symmetry.h"

#include <catch2/catch_test_macros.hpp>
#include <vector>

using namespace mipx;

TEST_CASE("SymmetryManager: equal columns in different rows share no orbit", "[symmetry]") {
    // Alike but for the row: x0 <= 1 and 2 x1 <= 1, scaled to equal entries.
    LpProblem lp;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {1.0, 0.5};
    std::vector<Triplet> trips = {{0, 0, 1.0}, {1, 1, 1.0}};
    lp.matrix = SparseMatrix(2, 2, std::move(trips));

    SymmetryManager manager;
    manager.detect(lp);
    CHECK_FALSE(manager.hasSymmetry());
    // A row x1 <= x0 or x0 <= x1 would cut off points of the model.
    CHECK(manager.addSymmetryCuts(lp) == 0);
}

TEST_CASE("SymmetryManager: equal columns form one orbit", "[symmetry]") {
    LpProblem lp;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.0};
    std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 1, 1.0}};
    lp.matrix = SparseMatrix(1, 2, std::move(trips));

    SymmetryManager manager;
    manager.detect(lp);
    REQUIRE(manager.hasSymmetry());
    CHECK(manager.orbits().size() == 1);
    CHECK(manager.orbits()[0] == std::vector<Index>{0, 1});
}

TEST_CASE("No symmetry on asymmetric problem", "[symmetry]") {
    LpProblem lp;
    lp.num_cols = 2;
    lp.obj = {1.0, 2.0};  // different objectives
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary};
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.0};
    std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 1, 1.0}};
    lp.matrix = SparseMatrix(1, 2, std::move(trips));

    SymmetryManager manager;
    manager.detect(lp);
    CHECK_FALSE(manager.hasSymmetry());
}

TEST_CASE("Symmetry on problem with only continuous vars is skipped", "[symmetry]") {
    LpProblem lp;
    lp.num_cols = 2;
    lp.obj = {1.0, 1.0};
    lp.col_lower = {0.0, 0.0};
    lp.col_upper = {1.0, 1.0};
    lp.col_type = {VarType::Continuous, VarType::Continuous};
    lp.num_rows = 1;
    lp.row_lower = {-kInf};
    lp.row_upper = {1.0};
    std::vector<Triplet> trips = {{0, 0, 1.0}, {0, 1, 1.0}};
    lp.matrix = SparseMatrix(1, 2, std::move(trips));

    // Column-signature detect skips continuous vars.
    SymmetryManager manager;
    manager.detect(lp);
    CHECK_FALSE(manager.hasSymmetry());
}

TEST_CASE("SymmetryManager: four-variable orbit determinism", "[symmetry]") {
    LpProblem lp;
    lp.num_cols = 4;
    lp.obj = {1.0, 1.0, 2.0, 2.0};
    lp.col_lower = {0.0, 0.0, 0.0, 0.0};
    lp.col_upper = {1.0, 1.0, 1.0, 1.0};
    lp.col_type = {VarType::Binary, VarType::Binary, VarType::Binary, VarType::Binary};
    lp.num_rows = 2;
    lp.row_lower = {-kInf, -kInf};
    lp.row_upper = {1.0, 1.0};
    std::vector<Triplet> trips = {
        {0, 0, 1.0},
        {0, 1, 1.0},
        {1, 2, 1.0},
        {1, 3, 1.0},
    };
    lp.matrix = SparseMatrix(2, 4, std::move(trips));

    // Run detection twice and verify determinism.
    SymmetryManager m1, m2;
    m1.detect(lp);
    m2.detect(lp);
    REQUIRE(m1.orbits().size() == m2.orbits().size());
    for (std::size_t i = 0; i < m1.orbits().size(); ++i) {
        CHECK(m1.orbits()[i] == m2.orbits()[i]);
    }
}
