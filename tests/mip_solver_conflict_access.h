#pragma once

#include "mipx/mip_solver.h"

#include <cstdint>

namespace mipx::test {

struct MipSolverConflictAccess {
    static const auto& clauses(const MipSolver& solver) { return solver.conflict_pool_; }
    static std::uint64_t conflictWork(const MipSolver& solver) { return solver.conflictWork(); }
    /// The conflict back-off's window, which small models never fill.
    static void setBackOffWindow(MipSolver& solver, std::uint64_t work) {
        solver.conflict_back_off_window_ = work;
    }
    /// The pool size from which the clauses are read by their watches.
    static void setMinWatchedPool(MipSolver& solver, std::size_t clauses) {
        solver.min_watched_pool_ = clauses;
    }
};

}  // namespace mipx::test
