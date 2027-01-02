#pragma once

#include "mipx/mip_solver.h"

namespace mipx::test {

/// Has a solve's time run out at a chosen LP re-solve of the root cuts, however
/// fast the machine is.
struct MipSolverRootCutTimeoutAccess {
    /// The re-solve of root cut round `round`, counted from 0.
    static void atRound(MipSolver& solver, Int round) { solver.root_cut_timeout_round_ = round; }
    /// The re-solve after the cuts that a restart carries over.
    static void atCarriedCuts(MipSolver& solver) {
        solver.root_cut_timeout_round_ = MipSolver::kCarriedCutsRound;
    }
};

}  // namespace mipx::test
