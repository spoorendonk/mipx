#pragma once

/// @file solve_lp.h

#include "mipx/logger.h"
#include "mipx/lp_problem.h"
#include "options.h"

namespace mipx::cli {

/// Solve the LP `lp` and report it. `barrier` lacks the options of a single
/// solve. Returns the exit code.
int solveLp(const CliOptions& options, const LpProblem& lp, const PresolveOptions& presolve,
            const BarrierOptions& barrier, Logger& log);

}  // namespace mipx::cli
