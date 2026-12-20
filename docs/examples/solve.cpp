#include "mipx/lp_problem.h"
#include "mipx/mip_solver.h"

#include <cstdio>

int main() {
    // max 5 x1 + 6 x2 over three rows, x1 and x2 integer and nonnegative
    mipx::LpProblem model;
    model.sense = mipx::Sense::Maximize;
    model.num_cols = 2;
    model.obj = {5, 6};
    model.col_lower = {0, 0};
    model.col_upper = {mipx::kInf, mipx::kInf};
    model.col_type = {mipx::VarType::Integer, mipx::VarType::Integer};
    model.num_rows = 3;
    model.matrix = mipx::SparseMatrix(
        3, 2, {{0, 0, -3}, {0, 1, 5}, {1, 0, 5}, {1, 1, 7}, {2, 0, 4}, {2, 1, -3}});
    model.row_lower = {-mipx::kInf, -mipx::kInf, -mipx::kInf};
    model.row_upper = {20, 36, 23};

    mipx::MipSolver solver;
    solver.setVerbose(false);
    solver.load(model);
    const mipx::MipResult result = solver.solve();
    if (result.status != mipx::Status::Optimal) {
        return 1;
    }
    const auto& x = result.solution;
    std::printf("%g at (%g, %g)\n", result.objective, x[0], x[1]);
}
